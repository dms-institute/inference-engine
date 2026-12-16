#pragma once
// Small JSON parser (enough for config.json, tokenizer.json and safetensors headers).
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dmsi::json {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;  // keeps file order

    const Value* find(std::string_view k) const {
        for (auto& [key, v] : obj) if (key == k) return &v;
        return nullptr;
    }
    const Value& operator[](std::string_view k) const {
        if (auto* v = find(k)) return *v;
        throw std::runtime_error("json: missing key " + std::string(k));
    }
    double number_or(std::string_view k, double d) const {
        auto* v = find(k);
        return v && v->type == Number ? v->num : d;
    }
    bool bool_or(std::string_view k, bool d) const {
        auto* v = find(k);
        return v && v->type == Bool ? v->b : d;
    }
};

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}
    Value parse() {
        Value v = value();
        ws();
        return v;
    }

private:
    std::string_view s_;
    size_t i_ = 0;
    [[noreturn]] void fail(const char* what) { throw std::runtime_error(std::string("json: ") + what + " at " + std::to_string(i_)); }
    void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_; }
    char peek() { ws(); if (i_ >= s_.size()) fail("eof"); return s_[i_]; }
    void expect(char c) { if (peek() != c) fail("unexpected char"); ++i_; }

    static void utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) out += char(0xC0 | (cp >> 6)), out += char(0x80 | (cp & 0x3F));
        else if (cp < 0x10000) out += char(0xE0 | (cp >> 12)), out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
        else out += char(0xF0 | (cp >> 18)), out += char(0x80 | ((cp >> 12) & 0x3F)), out += char(0x80 | ((cp >> 6) & 0x3F)), out += char(0x80 | (cp & 0x3F));
    }
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) fail("bad \\u");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("bad hex");
        }
        return v;
    }
    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (i_ >= s_.size()) fail("eof in string");
            char c = s_[i_++];
            if (c == '"') break;
            if (c != '\\') { out += c; continue; }
            char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        i_ += 2;
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }
    Value value() {
        Value v;
        char c = peek();
        if (c == '{') {
            v.type = Value::Object;
            ++i_;
            if (peek() == '}') { ++i_; return v; }
            while (true) {
                std::string k = string();
                expect(':');
                v.obj.emplace_back(std::move(k), value());
                char d = peek();
                ++i_;
                if (d == '}') break;
                if (d != ',') fail("expected , or }");
            }
        } else if (c == '[') {
            v.type = Value::Array;
            ++i_;
            if (peek() == ']') { ++i_; return v; }
            while (true) {
                v.arr.push_back(value());
                char d = peek();
                ++i_;
                if (d == ']') break;
                if (d != ',') fail("expected , or ]");
            }
        } else if (c == '"') {
            v.type = Value::String;
            v.str = string();
        } else if (s_.substr(i_, 4) == "true") {
            v.type = Value::Bool, v.b = true, i_ += 4;
        } else if (s_.substr(i_, 5) == "false") {
            v.type = Value::Bool, v.b = false, i_ += 5;
        } else if (s_.substr(i_, 4) == "null") {
            i_ += 4;
        } else {
            size_t st = i_;
            while (i_ < s_.size() && (isdigit((unsigned char)s_[i_]) || s_[i_] == '-' || s_[i_] == '+' || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E')) ++i_;
            if (st == i_) fail("unexpected token");
            v.type = Value::Number;
            v.num = std::stod(std::string(s_.substr(st, i_ - st)));
        }
        return v;
    }
};

inline Value parse(std::string_view s) { return Parser(s).parse(); }

}  // namespace dmsi::json
