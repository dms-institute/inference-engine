#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dmsi::llm {

static const char kMagic[8] = {'D', 'M', 'S', 'I', 'M', 'D', 'L', '1'};
static const char* kMatNames[kMatsPerLayer] = {"q", "k", "v", "o", "gate", "up", "down"};

// ---------------------------------------------------------------- config
std::string Config::to_text() const {
    std::ostringstream o;
    o << "arch=" << arch << "\nn_layers=" << n_layers << "\nd_model=" << d_model << "\nn_heads=" << n_heads
      << "\nn_kv_heads=" << n_kv_heads << "\nhead_dim=" << head_dim << "\nd_ff=" << d_ff << "\nvocab=" << vocab
      << "\nrms_eps=" << rms_eps << "\nrope_theta=" << rope_theta << "\nqkv_bias=" << qkv_bias
      << "\nmax_ctx=" << max_ctx << "\ntotal_bits=" << total_bits << "\ncoarse_bits=" << coarse_bits
      << "\nlm_bits=" << lm_bits << "\neos=";
    for (size_t i = 0; i < eos.size(); ++i) o << (i ? "," : "") << eos[i];
    o << "\n";
    return o.str();
}

Config Config::from_text(const std::string& s) {
    Config c;
    std::istringstream in(s);
    std::string line;
    while (std::getline(in, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "arch") c.arch = v;
        else if (k == "n_layers") c.n_layers = std::stoi(v);
        else if (k == "d_model") c.d_model = std::stoi(v);
        else if (k == "n_heads") c.n_heads = std::stoi(v);
        else if (k == "n_kv_heads") c.n_kv_heads = std::stoi(v);
        else if (k == "head_dim") c.head_dim = std::stoi(v);
        else if (k == "d_ff") c.d_ff = std::stoi(v);
        else if (k == "vocab") c.vocab = std::stoi(v);
        else if (k == "rms_eps") c.rms_eps = std::stof(v);
        else if (k == "rope_theta") c.rope_theta = std::stof(v);
        else if (k == "qkv_bias") c.qkv_bias = v == "1";
        else if (k == "max_ctx") c.max_ctx = std::stoi(v);
        else if (k == "total_bits") c.total_bits = std::stoi(v);
        else if (k == "coarse_bits") c.coarse_bits = std::stoi(v);
        else if (k == "lm_bits") c.lm_bits = std::stoi(v);
        else if (k == "eos") {
            std::istringstream e(v);
            std::string x;
            while (std::getline(e, x, ',')) if (!x.empty()) c.eos.push_back(std::stoi(x));
        }
    }
    return c;
}

// ---------------------------------------------------------------- writer
ModelWriter::ModelWriter(const std::string& path) : path_(path) {
    f_ = std::fopen(path.c_str(), "wb");
    if (!f_) throw std::runtime_error("cannot write " + path);
}
void ModelWriter::write(const void* p, size_t n) {
    if (std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("write failed");
    off_ += n;
}
void ModelWriter::pad() {
    static const char z[64] = {};
    size_t r = off_ % 64;
    if (r) write(z, 64 - r);
}
static void w_u32(ModelWriter&, std::string& b, uint32_t v) { b.append((const char*)&v, 4); }

void ModelWriter::header(const Config& c, const Tokenizer& t) {
    write(kMagic, 8);
    uint32_t ver = 1;
    write(&ver, 4);
    std::string cfg = c.to_text(), tok;
    t.serialize(tok);
    uint32_t n = uint32_t(cfg.size());
    write(&n, 4);
    write(cfg.data(), cfg.size());
    uint64_t tn = tok.size();
    write(&tn, 8);
    write(tok.data(), tok.size());
}

void ModelWriter::f32(const std::string& name, const std::vector<float>& v) {
    std::string h;
    w_u32(*this, h, uint32_t(name.size()));
    h += name;
    w_u32(*this, h, 0);
    uint64_t cnt = v.size();
    h.append((const char*)&cnt, 8);
    write(h.data(), h.size());
    pad();
    write(v.data(), v.size() * 4);
    ++n_tensors_;
}

void ModelWriter::qmat(const std::string& name, const QMatrixData& q, uint32_t asset) {
    std::string h;
    w_u32(*this, h, uint32_t(name.size()));
    h += name;
    w_u32(*this, h, 1);
    const QMatrix& m = q.m;
    for (uint32_t v : {uint32_t(m.rows), uint32_t(m.cols), uint32_t(m.coarse_bits), uint32_t(m.fine_bits),
                       uint32_t(m.rotated), uint32_t(m.rows_per_tile), asset})
        w_u32(*this, h, v);
    write(h.data(), h.size());
    pad();
    write(q.scale.data(), q.scale.size() * 2);
    pad();
    write(q.zero.data(), q.zero.size() * 2);
    pad();
    write(q.coarse.data(), q.coarse.size());
    ++n_tensors_;
}

void ModelWriter::finish() {
    // trailer: tensor count, so the reader can loop
    uint32_t end_marker = 0xFFFFFFFFu;
    write(&end_marker, 4);
    std::fclose(f_);
    f_ = nullptr;
}

// ---------------------------------------------------------------- loader
Model::Model(const std::string& path, int threads, int ctx) : path_(path) {
    pool_ = std::make_unique<ThreadPool>(threads);
    ctx_override_ = ctx;
    load();
}

Model::~Model() {
    fine_.reset();
    if (map_) ::munmap(map_, map_size_);
}

void Model::load() {
    int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path_);
    struct stat st {};
    ::fstat(fd, &st);
    map_size_ = size_t(st.st_size);
    map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed");
    const uint8_t* base = (const uint8_t*)map_;
    const uint8_t* p = base;
    if (std::memcmp(p, kMagic, 8) != 0) throw std::runtime_error("not a .dmsi model");
    p += 12;
    auto u32 = [&] { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
    auto align = [&] { size_t o = size_t(p - base); if (o % 64) p += 64 - o % 64; };
    uint32_t cl = u32();
    cfg_ = Config::from_text(std::string((const char*)p, cl));
    p += cl;
    uint64_t tl;
    std::memcpy(&tl, p, 8);
    p += 8;
    const uint8_t* tp = p;
    tok_ = Tokenizer::deserialize(tp);
    p += tl;

    layers_.resize(cfg_.n_layers);
    fine_asset_.assign(size_t(cfg_.n_layers) * kMatsPerLayer, 0);
    for (;;) {
        uint32_t nl = u32();
        if (nl == 0xFFFFFFFFu) break;
        std::string name((const char*)p, nl);
        p += nl;
        uint32_t kind = u32();
        if (kind == 0) {
            uint64_t cnt;
            std::memcpy(&cnt, p, 8);
            p += 8;
            align();
            const float* data = (const float*)p;
            p += cnt * 4;
            resident_bytes_ += cnt * 4;
            if (name == "norm") final_norm_ = data;
            else {
                int l = std::stoi(name.substr(1));
                std::string what = name.substr(name.find('.') + 1);
                auto& L = layers_[l];
                if (what == "attn_norm") L.attn_norm = data;
                else if (what == "mlp_norm") L.mlp_norm = data;
                else if (what == "bq") L.bq = data;
                else if (what == "bk") L.bk = data;
                else if (what == "bv") L.bv = data;
            }
        } else {
            QMatrix m;
            m.rows = int(u32()), m.cols = int(u32()), m.coarse_bits = int(u32()), m.fine_bits = int(u32());
            m.rotated = u32() != 0;
            m.rows_per_tile = int(u32());
            uint32_t asset = u32();
            size_t ng = size_t(m.rows) * m.groups();
            align();
            m.scale = (const uint16_t*)p;
            p += ng * 2;
            align();
            m.zero = (const uint16_t*)p;
            p += ng * 2;
            align();
            m.coarse = p;
            p += ng * block_bytes(m.coarse_bits);
            resident_bytes_ += m.resident_bytes();
            fine_bytes_ += m.fine_bytes();
            if (name == "embed") embed_ = m;
            else if (name == "lm_head") lm_head_ = m;
            else {
                int l = std::stoi(name.substr(1));
                std::string what = name.substr(name.find('.') + 1);
                for (int k = 0; k < kMatsPerLayer; ++k)
                    if (what == kMatNames[k]) {
                        layers_[l].m[k] = m;
                        fine_asset_[size_t(l) * kMatsPerLayer + k] = asset;
                    }
            }
        }
    }
    if (ctx_override_ > 0) cfg_.max_ctx = ctx_override_;
    const size_t kv = size_t(cfg_.n_kv_heads) * cfg_.head_dim;
    k_cache_.assign(size_t(cfg_.n_layers) * cfg_.max_ctx * kv, 0.f);
    v_cache_.assign(size_t(cfg_.n_layers) * cfg_.max_ctx * kv, 0.f);
}

std::vector<FineMatrixInfo> Model::fine_layout() const {
    std::vector<FineMatrixInfo> out;
    for (int l = 0; l < cfg_.n_layers; ++l)
        for (int k = 0; k < kMatsPerLayer; ++k)
            out.push_back({l, k, fine_asset_[size_t(l) * kMatsPerLayer + k], layers_[l].m[k].n_tiles()});
    return out;
}

// ---------------------------------------------------------------- forward
namespace {

void rmsnorm(const float* x, const float* w, float* out, int d, float eps) {
    double ss = 0;
    for (int i = 0; i < d; ++i) ss += double(x[i]) * x[i];
    float r = float(1.0 / std::sqrt(ss / d + eps));
    for (int i = 0; i < d; ++i) out[i] = x[i] * r * w[i];
}

void rope(float* v, int n_heads, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        double freq = std::pow(double(theta), -2.0 * i / head_dim);
        double a = pos * freq;
        float c = float(std::cos(a)), s = float(std::sin(a));
        for (int h = 0; h < n_heads; ++h) {
            float* x = v + size_t(h) * head_dim;
            float x1 = x[i], x2 = x[i + half];
            x[i] = x1 * c - x2 * s;
            x[i + half] = x2 * c + x1 * s;
        }
    }
}

}  // namespace

void Model::forward(const int32_t* tokens, int n, int pos0, QMode mode, bool all_logits, std::vector<float>& logits) {
    const Config& c = cfg_;
    if (pos0 + n > c.max_ctx) throw std::runtime_error("context full");
    const bool full = mode == QMode::Full;
    if (full && !fine_) throw std::runtime_error("full mode needs a fine source");
    const int d = c.d_model, kvd = c.n_kv_heads * c.head_dim, qd = c.n_heads * c.head_dim;
    ThreadPool& pool = *pool_;
    if (full) ++stats.passes_full, stats.tokens_full += uint64_t(n), fine_->begin_pass();
    else ++stats.passes_coarse, stats.tokens_coarse += uint64_t(n);

    std::vector<float> x(size_t(n) * d), h(size_t(n) * d), q(size_t(n) * qd), k(size_t(n) * kvd), v(size_t(n) * kvd),
        att(size_t(n) * qd), g(size_t(n) * c.d_ff), u(size_t(n) * c.d_ff), tmp(size_t(n) * d);
    ActQ aq;
    for (int t = 0; t < n; ++t) {
        float* row = x.data() + size_t(t) * d;
        if (embed_.rows) dequant_row(embed_, tokens[t], nullptr, row);
        else {  // tied: lm_head row, stored rotated (W H); H is symmetric and orthonormal, so W = (W H) H
            dequant_row(lm_head_, tokens[t], nullptr, row);
            fwht64(row, size_t(d));
        }
    }

    auto prep = [&](std::vector<float>& in, int cols) {  // rotate + quantize activations for a rotated matrix
        fwht64(in.data(), in.size());
        quantize_act(in.data(), n, cols, aq);
    };
    auto mm = [&](int l, int mat, float* out) {
        const uint8_t* const* tiles = full ? fine_->tiles(l, mat) : nullptr;
        qmatmul(layers_[l].m[mat], aq, out, mode, tiles, pool);
    };

    for (int l = 0; l < c.n_layers; ++l) {
        const LayerWeights& L = layers_[l];
        for (int t = 0; t < n; ++t) rmsnorm(x.data() + size_t(t) * d, L.attn_norm, h.data() + size_t(t) * d, d, c.rms_eps);
        prep(h, d);
        mm(l, Q, q.data());
        mm(l, K, k.data());
        mm(l, V, v.data());
        float* kc = k_cache_.data() + size_t(l) * c.max_ctx * kvd;
        float* vc = v_cache_.data() + size_t(l) * c.max_ctx * kvd;
        for (int t = 0; t < n; ++t) {
            if (L.bq) for (int i = 0; i < qd; ++i) q[size_t(t) * qd + i] += L.bq[i];
            if (L.bk) for (int i = 0; i < kvd; ++i) k[size_t(t) * kvd + i] += L.bk[i];
            if (L.bv) for (int i = 0; i < kvd; ++i) v[size_t(t) * kvd + i] += L.bv[i];
            rope(q.data() + size_t(t) * qd, c.n_heads, c.head_dim, pos0 + t, c.rope_theta);
            rope(k.data() + size_t(t) * kvd, c.n_kv_heads, c.head_dim, pos0 + t, c.rope_theta);
            std::memcpy(kc + size_t(pos0 + t) * kvd, k.data() + size_t(t) * kvd, kvd * 4);
            std::memcpy(vc + size_t(pos0 + t) * kvd, v.data() + size_t(t) * kvd, kvd * 4);
        }
        // attention: one task per (token, head)
        const int group = c.n_heads / c.n_kv_heads;
        const float scale = 1.f / std::sqrt(float(c.head_dim));
        pool.parallel_for(int64_t(n) * c.n_heads, 1, [&](int64_t b, int64_t e) {
            std::vector<float> sc(size_t(pos0 + n));
            for (int64_t idx = b; idx < e; ++idx) {
                const int t = int(idx / c.n_heads), hh = int(idx % c.n_heads), kvh = hh / group;
                const int T = pos0 + t + 1;
                const float* qv = q.data() + size_t(t) * qd + size_t(hh) * c.head_dim;
                float mx = -1e30f;
                for (int p = 0; p < T; ++p) {
                    const float* kv = kc + size_t(p) * kvd + size_t(kvh) * c.head_dim;
                    float s = 0.f;
                    for (int i = 0; i < c.head_dim; ++i) s += qv[i] * kv[i];
                    sc[p] = s * scale;
                    mx = std::max(mx, sc[p]);
                }
                float sum = 0.f;
                for (int p = 0; p < T; ++p) sc[p] = std::exp(sc[p] - mx), sum += sc[p];
                float* o = att.data() + size_t(t) * qd + size_t(hh) * c.head_dim;
                std::fill(o, o + c.head_dim, 0.f);
                for (int p = 0; p < T; ++p) {
                    const float* vv = vc + size_t(p) * kvd + size_t(kvh) * c.head_dim;
                    const float w = sc[p] / sum;
                    for (int i = 0; i < c.head_dim; ++i) o[i] += w * vv[i];
                }
            }
        });
        prep(att, qd);
        mm(l, O, tmp.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];

        for (int t = 0; t < n; ++t) rmsnorm(x.data() + size_t(t) * d, L.mlp_norm, h.data() + size_t(t) * d, d, c.rms_eps);
        prep(h, d);
        mm(l, GATE, g.data());
        mm(l, UP, u.data());
        for (size_t i = 0; i < g.size(); ++i) {
            float a = g[i];
            g[i] = a / (1.f + std::exp(-a)) * u[i];
        }
        prep(g, c.d_ff);
        mm(l, DOWN, tmp.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];
        if (full) fine_->end_layer(l);
    }
    if (full) fine_->end_pass();

    const int first = all_logits ? 0 : n - 1, nl = n - first;
    std::vector<float> fin(size_t(nl) * d);
    for (int t = 0; t < nl; ++t) rmsnorm(x.data() + size_t(first + t) * d, final_norm_, fin.data() + size_t(t) * d, d, c.rms_eps);
    fwht64(fin.data(), fin.size());
    quantize_act(fin.data(), nl, d, aq);
    logits.resize(size_t(nl) * lm_head_.rows);
    qmatmul(lm_head_, aq, logits.data(), QMode::Coarse, nullptr, pool);
}

}  // namespace dmsi::llm
