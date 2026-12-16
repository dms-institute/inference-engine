#include "tokenizer.hpp"

#include "json.hpp"

#include <algorithm>
#include <climits>
#include <functional>
#include <cstring>
#include <stdexcept>

namespace dmsi::llm {
namespace {

// GPT-2 byte <-> printable unicode mapping
struct ByteMap {
    std::string enc[256];               // byte -> UTF-8 of mapped char
    std::unordered_map<uint32_t, uint8_t> dec;
    ByteMap() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b)
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) bs.push_back(b), cs.push_back(256 + n++);
        for (size_t i = 0; i < bs.size(); ++i) {
            uint32_t cp = uint32_t(cs[i]);
            std::string s;
            if (cp < 0x80) s += char(cp);
            else s += char(0xC0 | (cp >> 6)), s += char(0x80 | (cp & 0x3F));
            enc[bs[i]] = s;
            dec[cp] = uint8_t(bs[i]);
        }
    }
};
const ByteMap& bytemap() {
    static ByteMap m;
    return m;
}

// UTF-8 decode (invalid bytes become U+FFFD-like single units so offsets still advance)
std::vector<uint32_t> to_cps(const std::string& s, std::vector<size_t>& offs) {
    std::vector<uint32_t> cps;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        int len;
        if (c < 0x80) cp = c, len = 1;
        else if ((c >> 5) == 6 && i + 1 < s.size()) cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F), len = 2;
        else if ((c >> 4) == 14 && i + 2 < s.size()) cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F), len = 3;
        else if ((c >> 3) == 30 && i + 3 < s.size()) cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F), len = 4;
        else cp = 0xFFFD, len = 1;
        offs.push_back(i);
        cps.push_back(cp);
        i += size_t(len);
    }
    offs.push_back(s.size());
    return cps;
}

bool is_space(uint32_t c) {
    return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
bool is_number(uint32_t c) {
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE) ||
           (c >= 0x660 && c <= 0x669) || (c >= 0x6F0 && c <= 0x6F9) || (c >= 0x966 && c <= 0x96F) ||
           (c >= 0x2070 && c <= 0x2079 && c != 0x2071) || (c >= 0x2080 && c <= 0x2089) || (c >= 0x2150 && c <= 0x2189) ||
           (c >= 0x2460 && c <= 0x249B) || (c >= 0xFF10 && c <= 0xFF19);
}
// Approximation of \p{L}: exact for ASCII; for other scripts, anything that is not a space,
// number, mark, punctuation or symbol block counts as a letter.
bool is_letter(uint32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (is_space(c) || is_number(c)) return false;
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c == 0xD7 || c == 0xF7) return false;
    if (c >= 0x300 && c <= 0x36F) return false;              // combining marks
    if (c >= 0x2000 && c <= 0x2BFF) return false;            // punctuation, symbols, arrows, math, boxes
    if (c >= 0x2E00 && c <= 0x2E7F) return false;
    if (c >= 0x3000 && c <= 0x303F) return false;            // CJK punctuation
    if (c >= 0xE000 && c <= 0xF8FF) return false;            // private use
    if (c >= 0xFE30 && c <= 0xFE4F) return false;
    if ((c >= 0xFF00 && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65)) return false;
    if (c >= 0x1F000 && c <= 0x1FAFF) return false;          // emoji and symbols
    if (c == 0xFFFD) return false;
    return true;
}
uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Pre-tokenizer for the Qwen2 / Llama-3 pattern:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,D}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> pretokenize(const std::string& s, int max_digits) {
    std::vector<size_t> offs;
    auto c = to_cps(s, offs);
    const size_t n = c.size();
    std::vector<std::string> out;
    auto other = [&](size_t k) { return !is_space(c[k]) && !is_letter(c[k]) && !is_number(c[k]); };
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        // 1. contractions
        if (c[i] == '\'' && i + 1 < n) {
            uint32_t a = lower(c[i + 1]), b = i + 2 < n ? lower(c[i + 2]) : 0;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j = i + 3;
            else if (a == 's' || a == 't' || a == 'm' || a == 'd') j = i + 2;
        }
        // 2. optional non-letter/number/newline prefix + letters
        if (j == i) {
            size_t k = i;
            if (!is_letter(c[k]) && !is_number(c[k]) && c[k] != '\r' && c[k] != '\n' && k + 1 < n && is_letter(c[k + 1])) ++k;
            if (is_letter(c[k])) {
                while (k < n && is_letter(c[k])) ++k;
                j = k;
            }
        }
        // 3. digits
        if (j == i && is_number(c[i])) {
            size_t k = i;
            while (k < n && is_number(c[k]) && int(k - i) < max_digits) ++k;
            j = k;
        }
        // 4. optional space + punctuation/symbols + trailing newlines
        if (j == i) {
            size_t k = i;
            if (c[k] == ' ' && k + 1 < n && other(k + 1)) ++k;
            if (other(k)) {
                while (k < n && other(k)) ++k;
                while (k < n && (c[k] == '\r' || c[k] == '\n')) ++k;
                j = k;
            }
        }
        // 5-7. whitespace
        if (j == i && is_space(c[i])) {
            size_t e = i;
            while (e < n && is_space(c[e])) ++e;
            size_t last_nl = SIZE_MAX;
            for (size_t k = i; k < e; ++k) if (c[k] == '\r' || c[k] == '\n') last_nl = k;
            if (last_nl != SIZE_MAX) j = last_nl + 1;          // \s*[\r\n]+
            else if (e == n) j = e;                            // \s+ at end
            else if (e - i > 1) j = e - 1;                     // \s+(?!\S)
            else j = e;                                        // \s+
        }
        if (j == i) j = i + 1;
        out.emplace_back(s.substr(offs[i], offs[j] - offs[i]));
        i = j;
    }
    return out;
}

void put_u32(std::string& o, uint32_t v) { o.append((const char*)&v, 4); }
void put_str(std::string& o, const std::string& s) { put_u32(o, uint32_t(s.size())); o += s; }
uint32_t get_u32(const uint8_t*& p) { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; }
std::string get_str(const uint8_t*& p) { uint32_t n = get_u32(p); std::string s((const char*)p, n); p += n; return s; }

}  // namespace

Tokenizer Tokenizer::from_hf_json(const std::string& text) {
    auto j = json::parse(text);
    Tokenizer t;
    const auto& model = j["model"];
    if (model["type"].str != "BPE") throw std::runtime_error("tokenizer: only byte-level BPE is supported");
    int32_t max_id = -1;
    for (auto& [tok, id] : model["vocab"].obj) max_id = std::max(max_id, int32_t(id.num));
    if (auto* added = j.find("added_tokens"))
        for (auto& a : added->arr) max_id = std::max(max_id, int32_t(a["id"].num));
    t.id_to_token_.assign(size_t(max_id) + 1, "");
    t.is_added_.assign(size_t(max_id) + 1, 0);
    for (auto& [tok, id] : model["vocab"].obj) t.id_to_token_[size_t(id.num)] = tok;
    for (auto& m : model["merges"].arr) {
        if (m.type == json::Value::String) {
            auto sp = m.str.find(' ');
            t.merges_.emplace_back(m.str.substr(0, sp), m.str.substr(sp + 1));
        } else {
            t.merges_.emplace_back(m.arr[0].str, m.arr[1].str);
        }
    }
    if (auto* added = j.find("added_tokens"))
        for (auto& a : added->arr) {
            size_t id = size_t(a["id"].num);
            t.id_to_token_[id] = a["content"].str;
            t.is_added_[id] = 1;
        }
    // Llama-3 style pre-tokenizer splits digits in runs of up to 3
    std::string pre;
    if (auto* p = j.find("pre_tokenizer")) {
        std::function<void(const json::Value&)> walk = [&](const json::Value& v) {
            if (v.type == json::Value::String) pre += v.str;
            for (auto& x : v.arr) walk(x);
            for (auto& [k, x] : v.obj) walk(x);
        };
        walk(*p);
    }
    t.max_digits = pre.find("\\p{N}{1,3}") != std::string::npos ? 3 : 1;
    t.build_index();
    return t;
}

void Tokenizer::build_index() {
    token_to_id_.clear();
    added_.clear();
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        if (id_to_token_[i].empty()) continue;
        if (is_added_[i]) added_.emplace_back(id_to_token_[i], int32_t(i));
        else token_to_id_.emplace(id_to_token_[i], int32_t(i));
    }
    std::sort(added_.begin(), added_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    merge_rank_.clear();
    for (size_t r = 0; r < merges_.size(); ++r) merge_rank_.emplace(merges_[r].first + '\x01' + merges_[r].second, int32_t(r));
}

void Tokenizer::encode_word(const std::string& bytes, std::vector<int32_t>& out) const {
    if (auto it = cache_.find(bytes); it != cache_.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
    }
    const auto& bm = bytemap();
    std::vector<std::string> sym;
    for (unsigned char b : bytes) sym.push_back(bm.enc[b]);
    while (sym.size() > 1) {
        int best = INT32_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = merge_rank_.find(sym[i] + '\x01' + sym[i + 1]);
            if (it != merge_rank_.end() && it->second < best) best = it->second, at = i;
        }
        if (best == INT32_MAX) break;
        sym[at] += sym[at + 1];
        sym.erase(sym.begin() + long(at) + 1);
    }
    std::vector<int32_t> ids;
    for (auto& s : sym) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) { ids.push_back(it->second); continue; }
        // should not happen for byte-level BPE: fall back to single bytes
        for (size_t k = 0; k < s.size();) {
            size_t len = ((unsigned char)s[k] < 0x80) ? 1 : 2;
            auto jt = token_to_id_.find(s.substr(k, len));
            if (jt != token_to_id_.end()) ids.push_back(jt->second);
            k += len;
        }
    }
    if (cache_.size() < 200000) cache_.emplace(bytes, ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    size_t i = 0, seg = 0;
    auto flush = [&](size_t end) {
        if (end > seg)
            for (auto& w : pretokenize(text.substr(seg, end - seg), max_digits)) encode_word(w, out);
    };
    while (i < text.size()) {
        bool matched = false;
        if (text[i] == '<' || !added_.empty())
            for (auto& [content, id] : added_) {
                if (!content.empty() && text.compare(i, content.size(), content) == 0) {
                    flush(i);
                    out.push_back(id);
                    i += content.size();
                    seg = i;
                    matched = true;
                    break;
                }
            }
        if (!matched) ++i;
    }
    flush(text.size());
    return out;
}

std::string Tokenizer::decode_one(int32_t id) const {
    if (id < 0 || size_t(id) >= id_to_token_.size()) return "";
    const std::string& t = id_to_token_[size_t(id)];
    if (is_added_[size_t(id)]) return t;
    const auto& bm = bytemap();
    std::vector<size_t> offs;
    std::string out;
    for (uint32_t cp : to_cps(t, offs)) {
        auto it = bm.dec.find(cp);
        if (it != bm.dec.end()) out += char(it->second);
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (auto id : ids) s += decode_one(id);
    return s;
}

void Tokenizer::serialize(std::string& o) const {
    put_u32(o, uint32_t(max_digits));
    put_u32(o, uint32_t(id_to_token_.size()));
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        o += char(is_added_[i]);
        put_str(o, id_to_token_[i]);
    }
    put_u32(o, uint32_t(merges_.size()));
    for (auto& [a, b] : merges_) put_str(o, a), put_str(o, b);
}

Tokenizer Tokenizer::deserialize(const uint8_t*& p) {
    Tokenizer t;
    t.max_digits = int(get_u32(p));
    uint32_t n = get_u32(p);
    t.id_to_token_.resize(n);
    t.is_added_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        t.is_added_[i] = *p++;
        t.id_to_token_[i] = get_str(p);
    }
    uint32_t m = get_u32(p);
    t.merges_.resize(m);
    for (uint32_t i = 0; i < m; ++i) {
        t.merges_[i].first = get_str(p);
        t.merges_[i].second = get_str(p);
    }
    t.build_index();
    return t;
}

}  // namespace dmsi::llm
