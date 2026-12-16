// dmsi-run: run a .dmsi model.
//
//   dmsi-run -m model.dmsi -p "prompt" [-n 128] [--mode full|draft|rss] [-k 4]
//            [--fine resident|stream|tiered] [--io-mbps N] [--ram-mb N] [--ssd-cache PATH --ssd-mb N]
//            [--temp 0] [--top-p 1] [--seed 1] [--threads N] [--chat]
//   dmsi-run -m model.dmsi --bench [--pp 512] [--tg 128]           speed, all modes (like llama-bench)
//   dmsi-run -m model.dmsi --check -p "..." [-n 64]                rss output == full output?
//   dmsi-run -m model.dmsi --ppl FILE [--chunks 40] [--mode full|draft]   perplexity
//
// Modes
//   full  : normal inference at total_bits (coarse + fine every token)
//   draft : coarse bits only (fast, lossy)
//   rss   : residual self-speculation: coarse drafts k tokens, full verifies them in one pass.
//           Greedy output is identical to `full`; the fine bits are read once per pass, not once per token.
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

using namespace dmsi;
using namespace dmsi::llm;
using clk = std::chrono::steady_clock;

namespace {

double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

int argmax(const float* v, int n) { return int(std::max_element(v, v + n) - v); }

struct Sampler {
    float temp = 0.f, top_p = 1.f;
    std::mt19937 rng{1};
    int operator()(const float* logits, int n) {
        if (temp <= 0.f) return argmax(logits, n);
        std::vector<std::pair<float, int>> p(static_cast<size_t>(n));
        float mx = *std::max_element(logits, logits + n);
        double sum = 0;
        for (int i = 0; i < n; ++i) p[size_t(i)] = {std::exp((logits[i] - mx) / temp), i}, sum += p[size_t(i)].first;
        std::sort(p.begin(), p.end(), [](auto& a, auto& b) { return a.first > b.first; });
        double cut = top_p * sum, acc = 0;
        size_t keep = 0;
        while (keep < p.size() && acc < cut) acc += p[keep++].first;
        std::uniform_real_distribution<double> u(0, acc);
        double r = u(rng), c = 0;
        for (size_t i = 0; i < keep; ++i) if ((c += p[i].first) >= r) return p[i].second;
        return p[0].second;
    }
};

struct Opts {
    std::string model, prompt = "The history of the Roman Empire", mode = "full", fine = "resident", ppl_file;
    std::string ssd_cache, tokenize_file;
    int ctx = 0, n = 128, k = 4, threads = 0, pp = 512, tg = 128, chunks = 40, ctx_chunk = 512;
    size_t ram_mb = 0, ssd_mb = 0;
    float temp = 0.f, top_p = 1.f;
    double io_mbps = 0;
    unsigned seed = 1;
    bool bench = false, check = false, chat = false, quiet = false;
};

struct GenStats {
    int prompt_tokens = 0, gen_tokens = 0;
    double prefill_s = 0, gen_s = 0;
    uint64_t verify_passes = 0, draft_tokens = 0, accepted = 0;
};

bool is_eos(const Config& c, int t) { return std::find(c.eos.begin(), c.eos.end(), t) != c.eos.end(); }

// Generates up to n tokens. mode: full | draft | rss.
std::vector<int32_t> generate(Model& m, const std::vector<int32_t>& prompt, const Opts& o, Sampler& samp,
                              GenStats& gs, bool stream_out) {
    const Config& c = m.config();
    const int V = m.tokenizer().vocab_size() < size_t(c.vocab) ? c.vocab : c.vocab;
    std::vector<float> logits;
    std::vector<int32_t> out;
    const bool rss = o.mode == "rss";
    const QMode base = o.mode == "draft" ? QMode::Coarse : QMode::Full;
    auto emit = [&](int t) {
        out.push_back(t);
        if (stream_out) {
            std::fputs(m.tokenizer().decode_one(t).c_str(), stdout);
            std::fflush(stdout);
        }
    };
    auto t0 = clk::now();
    m.forward(prompt.data(), int(prompt.size()), 0, base, false, logits);
    gs.prefill_s = secs(t0);
    gs.prompt_tokens = int(prompt.size());
    int pos = int(prompt.size());
    int last = samp(logits.data(), V);
    t0 = clk::now();
    emit(last);
    while (int(out.size()) < o.n && !is_eos(c, last) && pos + o.k + 2 < c.max_ctx) {
        if (!rss) {
            m.forward(&last, 1, pos, base, false, logits);
            ++pos;
            last = samp(logits.data(), V);
            emit(last);
            continue;
        }
        // draft k tokens with the resident coarse weights (KV of committed tokens is full precision)
        std::vector<int32_t> seq{last};
        int t = last;
        for (int i = 0; i < o.k; ++i) {
            m.forward(&t, 1, pos + i, QMode::Coarse, false, logits);
            t = argmax(logits.data(), V);
            seq.push_back(t);
        }
        gs.draft_tokens += uint64_t(o.k);
        // verify [last, d1..dk] in one full pass: fine bits are read once for all k+1 positions
        m.forward(seq.data(), int(seq.size()), pos, QMode::Full, true, logits);
        ++gs.verify_passes;
        int acc = 0;
        while (acc < o.k) {
            int want = argmax(logits.data() + size_t(acc) * V, V);
            if (want != seq[size_t(acc) + 1]) break;
            ++acc;
        }
        gs.accepted += uint64_t(acc);
        bool stop = false;
        for (int i = 1; i <= acc && !stop; ++i) {
            emit(seq[size_t(i)]);
            stop = is_eos(c, seq[size_t(i)]) || int(out.size()) >= o.n;
        }
        if (stop) break;
        last = argmax(logits.data() + size_t(acc) * V, V);  // correction (or bonus if all accepted)
        pos += acc + 1;
        emit(last);
    }
    gs.gen_s = secs(t0);
    gs.gen_tokens = int(out.size());
    if (int(out.size()) > o.n) out.resize(size_t(o.n));
    return out;
}

void attach_fine(Model& m, const Opts& o) {
    auto layout = m.fine_layout();
    if (o.fine == "resident") m.set_fine_source(make_resident_fine(m.fine_path(), layout));
    else if (o.fine == "stream") m.set_fine_source(make_direct_stream(m.fine_path(), layout, m.config().n_layers, 2, o.io_mbps));
    else if (o.fine == "tiered")
        m.set_fine_source(make_tiered_stream(m.fine_path(), layout, m.config().n_layers, o.ram_mb << 20, o.ssd_cache,
                                             o.ssd_mb << 20));
    else throw std::runtime_error("unknown --fine " + o.fine);
}

void print_stats(Model& m, const Opts& o, const GenStats& g) {
    std::fprintf(stderr, "\n\n[%s | fine: %s | %d threads]\n", o.mode.c_str(), m.fine_source() ? m.fine_source()->name() : "-",
                 m.pool().size());
    std::fprintf(stderr, "  prompt %d tok in %.2f s (%.1f tok/s)\n", g.prompt_tokens, g.prefill_s, g.prompt_tokens / g.prefill_s);
    std::fprintf(stderr, "  generated %d tok in %.2f s (%.2f tok/s)\n", g.gen_tokens, g.gen_s, g.gen_tokens / g.gen_s);
    if (o.mode == "rss" && g.verify_passes)
        std::fprintf(stderr, "  k=%d: %.1f%% of drafted tokens accepted, %.2f tokens per verify pass\n", o.k,
                     100.0 * g.accepted / g.draft_tokens, double(g.gen_tokens) / g.verify_passes);
    if (auto* f = m.fine_source())
        std::fprintf(stderr, "  residual: %llu passes, %.1f MB read from storage, %.2f s waiting for it\n",
                     (unsigned long long)f->stats.passes, f->stats.bytes_read / 1e6, f->stats.wait_ns / 1e9);
}

std::string chatml(const std::string& p) {
    return "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n";
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "-m") o.model = next();
        else if (a == "-p") o.prompt = next();
        else if (a == "-n") o.n = std::stoi(next());
        else if (a == "-k") o.k = std::stoi(next());
        else if (a == "--mode") o.mode = next();
        else if (a == "--fine") o.fine = next();
        else if (a == "--ram-mb") o.ram_mb = std::stoul(next());
        else if (a == "--ssd-cache") o.ssd_cache = next();
        else if (a == "--ssd-mb") o.ssd_mb = std::stoul(next());
        else if (a == "--temp") o.temp = std::stof(next());
        else if (a == "--top-p") o.top_p = std::stof(next());
        else if (a == "--seed") o.seed = unsigned(std::stoul(next()));
        else if (a == "--threads" || a == "-t") o.threads = std::stoi(next());
        else if (a == "--bench") o.bench = true;
        else if (a == "--pp") o.pp = std::stoi(next());
        else if (a == "--tg") o.tg = std::stoi(next());
        else if (a == "--check") o.check = true;
        else if (a == "--ppl") o.ppl_file = next();
        else if (a == "--chunks") o.chunks = std::stoi(next());
        else if (a == "--chat") o.chat = true;
        else if (a == "--io-mbps") o.io_mbps = std::stod(next());
        else if (a == "-c" || a == "--ctx") o.ctx = std::stoi(next());
        else if (a == "--tokenize") o.tokenize_file = next();
        else if (a == "-q") o.quiet = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (o.model.empty()) { std::fprintf(stderr, "usage: dmsi-run -m model.dmsi [-p prompt] [--mode full|draft|rss] ...\n"); return 1; }
    try {
        auto tl = clk::now();
        Model m(o.model, o.threads, o.ctx);
        const Config& c = m.config();
        std::fprintf(stderr, "loaded %s (%s, %d layers, %d=%d+%d bits) in %.1f s: resident %.0f MB, residual %.0f MB\n",
                     o.model.c_str(), c.arch.c_str(), c.n_layers, c.total_bits, c.coarse_bits, c.total_bits - c.coarse_bits,
                     secs(tl), m.resident_bytes() / 1e6, m.fine_bytes_total() / 1e6);
        attach_fine(m, o);
        Sampler samp;
        samp.temp = o.temp, samp.top_p = o.top_p, samp.rng.seed(o.seed);
        if (o.mode == "rss" && o.temp > 0) std::fprintf(stderr, "note: rss decodes greedily; --temp ignored\n");

        if (!o.tokenize_file.empty()) {  // print token ids of a file (tokenizer validation)
            std::ifstream f(o.tokenize_file, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            for (auto id : m.tokenizer().encode(ss.str())) std::printf("%d\n", id);
            return 0;
        }
        if (!o.ppl_file.empty()) {
            std::ifstream f(o.ppl_file);
            std::stringstream ss;
            ss << f.rdbuf();
            auto ids = m.tokenizer().encode(ss.str());
            const int L = o.ctx_chunk;
            QMode mode = o.mode == "draft" ? QMode::Coarse : QMode::Full;
            double nll = 0;
            long cnt = 0;
            std::vector<float> logits;
            auto t0 = clk::now();
            for (int w = 0; w < o.chunks && size_t(w + 1) * L <= ids.size(); ++w) {
                m.forward(ids.data() + size_t(w) * L, L, 0, mode, true, logits);
                // llama.cpp's convention (llama-perplexity): score only the second half of each chunk
                for (int t = L / 2; t < L - 1; ++t) {
                    const float* lg = logits.data() + size_t(t) * c.vocab;
                    float mx = *std::max_element(lg, lg + c.vocab);
                    double s = 0;
                    for (int j = 0; j < c.vocab; ++j) s += std::exp(double(lg[j] - mx));
                    nll += std::log(s) + mx - lg[ids[size_t(w) * L + t + 1]];
                    ++cnt;
                }
                std::fprintf(stderr, "\rchunk %d ppl %.4f", w + 1, std::exp(nll / cnt));
            }
            std::printf("\nperplexity (%s, %ld tokens, ctx %d): %.4f  [%.1f s]\n", o.mode.c_str(), cnt, L,
                        std::exp(nll / cnt), secs(t0));
            return 0;
        }

        if (o.bench) {
            std::vector<int32_t> pp(size_t(o.pp));
            auto ids = m.tokenizer().encode(o.prompt);
            for (int i = 0; i < o.pp; ++i) pp[size_t(i)] = ids[size_t(i) % ids.size()];
            std::vector<float> logits;
            std::printf("| mode  | k | fine          | pp%-4d tok/s | tg%-4d tok/s | tokens/pass | residual MB/tok |\n", o.pp, o.tg);
            std::printf("|-------|---|---------------|-------------|-------------|-------------|-----------------|\n");
            for (std::string mode : {"draft", "full", "rss"}) {
                Opts bo = o;
                bo.mode = mode;
                bo.n = o.tg;
                double pp_tps = 0;
                if (mode != "rss") {
                    auto t0 = clk::now();
                    m.forward(pp.data(), o.pp, 0, mode == "draft" ? QMode::Coarse : QMode::Full, false, logits);
                    pp_tps = o.pp / secs(t0);
                }
                auto before = m.fine_source()->stats;
                GenStats g;
                std::vector<int32_t> prompt(ids.begin(), ids.end());
                generate(m, prompt, bo, samp, g, false);
                auto after = m.fine_source()->stats;
                double mb_tok = (after.bytes_read - before.bytes_read) / 1e6 / std::max(1, g.gen_tokens);
                double tpp = mode == "rss" ? double(g.gen_tokens) / std::max<uint64_t>(1, g.verify_passes) : 1.0;
                std::printf("| %-5s | %s | %-13s | %11s | %11.2f | %11.2f | %15.2f |\n", mode.c_str(),
                            mode == "rss" ? std::to_string(o.k).c_str() : "-", mode == "draft" ? "-" : m.fine_source()->name(),
                            pp_tps > 0 ? std::to_string(int(pp_tps)).c_str() : "-", g.gen_tokens / g.gen_s, tpp, mb_tok);
                std::fflush(stdout);
            }
            return 0;
        }

        std::string text = o.chat ? chatml(o.prompt) : o.prompt;
        auto prompt = m.tokenizer().encode(text);
        if (o.check) {
            Opts a = o, b = o;
            a.mode = "full";
            b.mode = "rss";
            GenStats ga, gb;
            Sampler s1, s2;
            auto ta = generate(m, prompt, a, s1, ga, false);
            auto tb = generate(m, prompt, b, s2, gb, false);
            size_t same = 0;
            while (same < std::min(ta.size(), tb.size()) && ta[same] == tb[same]) ++same;
            bool ok = ta == tb;
            std::printf("full: %s\n----\nrss : %s\n----\n%s: %zu/%zu tokens identical; full %.2f tok/s, rss %.2f tok/s, %.2f tokens/pass\n",
                        m.tokenizer().decode(ta).c_str(), m.tokenizer().decode(tb).c_str(), ok ? "IDENTICAL" : "DIFFERENT",
                        same, ta.size(), ga.gen_tokens / ga.gen_s, gb.gen_tokens / gb.gen_s,
                        double(gb.gen_tokens) / std::max<uint64_t>(1, gb.verify_passes));
            return ok ? 0 : 2;
        }
        if (!o.quiet) std::fputs(o.prompt.c_str(), stdout);
        GenStats g;
        generate(m, prompt, o, samp, g, true);
        print_stats(m, o, g);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
