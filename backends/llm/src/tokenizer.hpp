#pragma once
// Byte-level BPE tokenizer (GPT-2 / Qwen2 / Llama-3 style), built from a Hugging Face tokenizer.json.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dmsi::llm {

class Tokenizer {
public:
    // Build from tokenizer.json contents.
    static Tokenizer from_hf_json(const std::string& json_text);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_one(int32_t id) const;
    size_t vocab_size() const { return id_to_token_.size(); }

    // Serialization into the .dmsi model file.
    void serialize(std::string& out) const;
    static Tokenizer deserialize(const uint8_t*& p);

    int max_digits = 1;  // \p{N} run length in the pre-tokenizer: Qwen2 = 1, Llama-3 = 3

private:
    void build_index();
    void encode_word(const std::string& bytes, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_token_;              // byte-level unicode form
    std::vector<uint8_t> is_added_;
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> added_;  // content -> id, longest first
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
};

}  // namespace dmsi::llm
