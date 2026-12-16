// LLM backend unit tests that need no model download: config round trip, tokenizer on a tiny vocab.
#include "model.hpp"
#include "tokenizer.hpp"

#include <cstdlib>
#include <iostream>

#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #c << "\n"; \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace dmsi::llm;

int main() {
    Config c;
    c.arch = "qwen2", c.n_layers = 3, c.d_model = 64, c.eos = {5, 7};
    auto c2 = Config::from_text(c.to_text());
    CHECK(c2.arch == "qwen2" && c2.n_layers == 3 && c2.d_model == 64 && c2.eos.size() == 2 && c2.eos[1] == 7);
    std::cout << "[PASS] config round trip\n";

    // byte-level BPE: "Ġ" is the mapped space. vocab has single chars, merges build "he", "hell", "Ġw"
    const char* tj = R"({
      "added_tokens": [{"id": 20, "content": "<|endoftext|>", "special": true}],
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type":"Split","pattern":{"Regex":"\\p{N}"}}]},
      "model": {"type": "BPE",
        "vocab": {"h":0,"e":1,"l":2,"o":3,"Ġ":4,"w":5,"r":6,"d":7,"he":8,"ll":9,"hell":10,"Ġw":11,"1":12,"2":13},
        "merges": ["h e", "l l", "he ll", "Ġ w"]}})";
    Tokenizer t = Tokenizer::from_hf_json(tj);
    auto ids = t.encode("hello world12<|endoftext|>");
    std::vector<int32_t> want = {10, 3, 11, 3, 6, 2, 7, 12, 13, 20};
    CHECK(ids == want);
    CHECK(t.decode(ids) == "hello world12<|endoftext|>");
    std::string blob;
    t.serialize(blob);
    const uint8_t* p = (const uint8_t*)blob.data();
    Tokenizer t2 = Tokenizer::deserialize(p);
    CHECK(t2.encode("hello world") == t.encode("hello world"));
    std::cout << "[PASS] byte-level BPE encode/decode/serialize\n";
    std::cout << "All llm tests passed.\n";
}
