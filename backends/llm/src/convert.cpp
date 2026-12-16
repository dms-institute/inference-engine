// dmsi-convert: Hugging Face (safetensors) Llama / Qwen2 model -> .dmsi (resident) + .dmsi.fine (residual tiles)
//
//   dmsi-convert HF_DIR OUT.dmsi [--bits 4] [--coarse 3] [--lm-bits 6] [--threads N] [--ctx 4096]
#include "json.hpp"
#include "model.hpp"
#include "velocity/archive_format.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace dmsi;
using namespace dmsi::llm;

namespace {

std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

struct TensorRef {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t bytes = 0;
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string& dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) throw std::runtime_error("cannot open dir " + dir);
        while (auto* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") open(dir + "/" + n);
        }
        closedir(d);
        if (tensors_.empty()) throw std::runtime_error("no .safetensors in " + dir);
    }
    bool has(const std::string& n) const { return tensors_.count(n) != 0; }
    std::vector<float> get(const std::string& n, std::vector<int64_t>* shape = nullptr) const {
        auto it = tensors_.find(n);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor " + n);
        const TensorRef& t = it->second;
        if (shape) *shape = t.shape;
        size_t cnt = 1;
        for (auto s : t.shape) cnt *= size_t(s);
        std::vector<float> out(cnt);
        if (t.dtype == "F32") std::memcpy(out.data(), t.data, cnt * 4);
        else if (t.dtype == "BF16") {
            for (size_t i = 0; i < cnt; ++i) {
                uint32_t b = uint32_t(((const uint16_t*)t.data)[i]) << 16;
                std::memcpy(&out[i], &b, 4);
            }
        } else if (t.dtype == "F16") {
            for (size_t i = 0; i < cnt; ++i) out[i] = fp16_to_f32(((const uint16_t*)t.data)[i]);
        } else throw std::runtime_error("unsupported dtype " + t.dtype);
        return out;
    }

private:
    void open(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        struct stat st {};
        ::fstat(fd, &st);
        void* m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("mmap " + path);
        const uint8_t* b = (const uint8_t*)m;
        uint64_t hl;
        std::memcpy(&hl, b, 8);
        auto h = json::parse(std::string_view((const char*)b + 8, hl));
        const uint8_t* data = b + 8 + hl;
        for (auto& [name, v] : h.obj) {
            if (name == "__metadata__") continue;
            TensorRef t;
            t.dtype = v["dtype"].str;
            for (auto& s : v["shape"].arr) t.shape.push_back(int64_t(s.num));
            size_t s0 = size_t(v["data_offsets"].arr[0].num), s1 = size_t(v["data_offsets"].arr[1].num);
            t.data = data + s0;
            t.bytes = s1 - s0;
            tensors_[name] = t;
        }
    }
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: dmsi-convert HF_DIR OUT.dmsi [--bits 4] [--coarse 3] [--lm-bits 6] [--threads N] [--ctx 4096]\n");
        return 1;
    }
    std::string dir = argv[1], out = argv[2];
    int bits = 4, coarse = 3, lm_bits = 6, threads = 0, ctx = 4096;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        int v = std::atoi(argv[i + 1]);
        if (a == "--bits") bits = v;
        else if (a == "--coarse") coarse = v;
        else if (a == "--lm-bits") lm_bits = v;
        else if (a == "--threads") threads = v;
        else if (a == "--ctx") ctx = v;
    }
    auto t0 = std::chrono::steady_clock::now();
    try {
        auto cj = json::parse(slurp(dir + "/config.json"));
        Config c;
        c.arch = cj["model_type"].str;
        if (c.arch != "llama" && c.arch != "qwen2" && c.arch != "mistral")
            std::fprintf(stderr, "warning: architecture %s not tested; assuming Llama-style layout\n", c.arch.c_str());
        c.n_layers = int(cj["num_hidden_layers"].num);
        c.d_model = int(cj["hidden_size"].num);
        c.n_heads = int(cj["num_attention_heads"].num);
        c.n_kv_heads = int(cj.number_or("num_key_value_heads", c.n_heads));
        c.head_dim = int(cj.number_or("head_dim", c.d_model / c.n_heads));
        c.d_ff = int(cj["intermediate_size"].num);
        c.vocab = int(cj["vocab_size"].num);
        c.rms_eps = float(cj.number_or("rms_norm_eps", 1e-6));
        c.rope_theta = float(cj.number_or("rope_theta", 10000.0));
        if (auto* rs = cj.find("rope_scaling"); rs && rs->type == json::Value::Object)
            std::fprintf(stderr, "warning: rope_scaling is not implemented; long contexts may degrade\n");
        c.max_ctx = ctx;
        c.total_bits = bits, c.coarse_bits = coarse, c.lm_bits = lm_bits;
        if (auto* e = cj.find("eos_token_id")) {
            if (e->type == json::Value::Number) c.eos.push_back(int32_t(e->num));
            for (auto& x : e->arr) c.eos.push_back(int32_t(x.num));
        }
        bool tied = cj.bool_or("tie_word_embeddings", false);
        Tokenizer tok = Tokenizer::from_hf_json(slurp(dir + "/tokenizer.json"));
        // also stop on chat end-of-turn tokens when present
        for (const char* stop : {"<|im_end|>", "<|eot_id|>", "<|endoftext|>"}) {
            auto ids = tok.encode(stop);
            if (ids.size() == 1 && std::find(c.eos.begin(), c.eos.end(), ids[0]) == c.eos.end()) c.eos.push_back(ids[0]);
        }

        SafeTensors st(dir);
        c.qkv_bias = st.has("model.layers.0.self_attn.q_proj.bias");
        ThreadPool pool(threads);
        ModelWriter w(out);
        w.header(c, tok);
        velocity::VpakWriter fine(out + ".fine");
        size_t resident = 0, fine_bytes = 0;

        auto lin = [&](const std::string& hf, int total, int co, bool rotate) {
            std::vector<int64_t> shape;
            auto wv = st.get(hf, &shape);
            return quantize_matrix(wv.data(), int(shape[0]), int(shape[1]), total, co, rotate, &pool);
        };
        // embedding: 8-bit, not rotated (row lookups). Tied models look rows up in lm_head instead.
        const bool share = tied || !st.has("lm_head.weight");
        if (!share) {
            auto q = lin("model.embed_tokens.weight", 8, 8, false);
            w.qmat("embed", q, 0);
            resident += q.m.resident_bytes();
        }
        const char* hf_names[kMatsPerLayer] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                               "self_attn.o_proj", "mlp.gate_proj",    "mlp.up_proj",
                                               "mlp.down_proj"};
        const char* names[kMatsPerLayer] = {"q", "k", "v", "o", "gate", "up", "down"};
        for (int l = 0; l < c.n_layers; ++l) {
            std::string pre = "model.layers." + std::to_string(l) + ".";
            std::string me = "L" + std::to_string(l) + ".";
            w.f32(me + "attn_norm", st.get(pre + "input_layernorm.weight"));
            w.f32(me + "mlp_norm", st.get(pre + "post_attention_layernorm.weight"));
            if (c.qkv_bias) {
                w.f32(me + "bq", st.get(pre + "self_attn.q_proj.bias"));
                w.f32(me + "bk", st.get(pre + "self_attn.k_proj.bias"));
                w.f32(me + "bv", st.get(pre + "self_attn.v_proj.bias"));
            }
            for (int k = 0; k < kMatsPerLayer; ++k) {
                uint32_t asset = uint32_t(1 + l * kMatsPerLayer + k);
                auto q = lin(pre + hf_names[k] + ".weight", bits, coarse, true);
                w.qmat(me + names[k], q, asset);
                for (size_t t = 0; t < q.tiles.size(); ++t)
                    if (!fine.add_tile({asset, velocity::TileIndex(t)}, q.tiles[t].data(), q.tiles[t].size(),
                                       velocity::CompressionCodec::None))
                        throw std::runtime_error("fine tile write failed");
                resident += q.m.resident_bytes();
                fine_bytes += q.m.fine_bytes();
            }
            std::fprintf(stderr, "\rlayer %d/%d", l + 1, c.n_layers);
        }
        std::fprintf(stderr, "\n");
        w.f32("norm", st.get("model.norm.weight"));
        {
            auto q = lin(share ? "model.embed_tokens.weight" : "lm_head.weight", lm_bits,
                         lm_bits, true);
            w.qmat("lm_head", q, 0);
            resident += q.m.resident_bytes();
        }
        w.finish();
        fine.finalize();
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("wrote %s: %s, %d layers, %d=%d+%d bits\n  resident %.1f MB, residual (streamable) %.1f MB, %.0f s\n",
                    out.c_str(), c.arch.c_str(), c.n_layers, bits, coarse, bits - coarse, resident / 1e6,
                    fine_bytes / 1e6, secs);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
