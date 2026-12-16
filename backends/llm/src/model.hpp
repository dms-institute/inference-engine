#pragma once
// DMSI LLM runtime: Llama / Qwen2-family decoder, coarse+fine weights, self-speculative decoding.
#include "dmsi/qmatrix.hpp"
#include "fine_source.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace dmsi::llm {

inline constexpr int kMatsPerLayer = 7;  // q k v o gate up down
enum Mat { Q = 0, K, V, O, GATE, UP, DOWN };

struct Config {
    std::string arch;
    int n_layers = 0, d_model = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, d_ff = 0, vocab = 0;
    float rms_eps = 1e-6f, rope_theta = 10000.f;
    bool qkv_bias = false;
    int max_ctx = 4096;
    int total_bits = 4, coarse_bits = 3, lm_bits = 6;
    std::vector<int32_t> eos;

    std::string to_text() const;
    static Config from_text(const std::string& s);
};

// .dmsi file writer (used by the converter)
class ModelWriter {
public:
    explicit ModelWriter(const std::string& path);
    void header(const Config& c, const Tokenizer& t);
    void f32(const std::string& name, const std::vector<float>& v);
    void qmat(const std::string& name, const QMatrixData& q, uint32_t fine_asset);
    void finish();

private:
    void pad();
    std::string path_;
    std::string buf_;
    std::vector<std::string> pending_;
    FILE* f_ = nullptr;
    uint64_t off_ = 0;
    uint32_t n_tensors_ = 0;
    long count_pos_ = 0;
    void write(const void* p, size_t n);
};

struct LayerWeights {
    const float *attn_norm = nullptr, *mlp_norm = nullptr;
    const float *bq = nullptr, *bk = nullptr, *bv = nullptr;
    QMatrix m[kMatsPerLayer];
};

struct RunStats {
    uint64_t passes_full = 0, passes_coarse = 0;
    uint64_t tokens_full = 0, tokens_coarse = 0;
};

class Model {
public:
    Model(const std::string& path, int threads, int ctx = 0);  // ctx > 0 overrides the KV cache length
    ~Model();

    const Config& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return tok_; }
    ThreadPool& pool() { return *pool_; }

    // Attach where fine (residual) tiles come from. Needed for QMode::Full.
    void set_fine_source(std::unique_ptr<FineSource> src) { fine_ = std::move(src); }
    FineSource* fine_source() { return fine_.get(); }
    std::string fine_path() const { return path_ + ".fine"; }
    std::vector<FineMatrixInfo> fine_layout() const;

    // Run n tokens at positions [pos0, pos0+n). Writes K/V into the cache at those positions.
    // logits: n x vocab if all_logits, else 1 x vocab for the last token.
    void forward(const int32_t* tokens, int n, int pos0, QMode mode, bool all_logits, std::vector<float>& logits);

    size_t resident_bytes() const { return resident_bytes_; }
    size_t fine_bytes_total() const { return fine_bytes_; }
    RunStats stats;

private:
    void load();
    std::string path_;
    Config cfg_;
    Tokenizer tok_;
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<FineSource> fine_;
    void* map_ = nullptr;
    size_t map_size_ = 0;
    std::vector<LayerWeights> layers_;
    QMatrix embed_, lm_head_;
    const float* final_norm_ = nullptr;
    std::vector<uint32_t> fine_asset_;  // per layer*7+mat
    size_t resident_bytes_ = 0, fine_bytes_ = 0;
    int ctx_override_ = 0;
    std::vector<float> k_cache_, v_cache_;  // [layer][pos][kv_dim]
};

}  // namespace dmsi::llm
