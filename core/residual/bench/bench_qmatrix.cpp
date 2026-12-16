// Fast-kernel throughput: one 4096 x 4096 layer, coarse (draft) vs full, n tokens per call.
//   qmatrix_bench [rows] [cols] [threads]
#include "dmsi/qmatrix.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace dmsi;

int main(int argc, char** argv) {
    int rows = argc > 1 ? std::atoi(argv[1]) : 4096, cols = argc > 2 ? std::atoi(argv[2]) : 4096;
    ThreadPool pool(argc > 3 ? std::atoi(argv[3]) : 0);
    std::mt19937 g(1);
    std::normal_distribution<float> d(0, 0.02f);
    std::vector<float> W(size_t(rows) * cols);
    for (auto& w : W) w = d(g);
    for (auto [tot, co] : {std::pair{4, 3}, std::pair{4, 2}}) {
        auto q = quantize_matrix(W.data(), rows, cols, tot, co, true, &pool);
        std::vector<const uint8_t*> tabs;
        for (auto& t : q.tiles) tabs.push_back(t.data());
        std::printf("%d=%d+%d  resident %.1f MB  fine %.1f MB  (%d threads)\n", tot, co, tot - co, q.m.resident_bytes() / 1e6,
                    q.m.fine_bytes() / 1e6, pool.size());
        for (int n : {1, 5, 17}) {
            std::vector<float> X(size_t(n) * cols), Y(size_t(n) * rows);
            for (auto& x : X) x = d(g) * 50;
            ActQ a;
            quantize_act(X.data(), n, cols, a);
            for (QMode mode : {QMode::Coarse, QMode::Full}) {
                int iters = 0;
                auto t0 = std::chrono::steady_clock::now();
                double el = 0;
                do {
                    qmatmul(q.m, a, Y.data(), mode, tabs.data(), pool);
                    ++iters;
                    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                } while (el < 0.5);
                double ms = el * 1e3 / iters;
                double bytes = q.m.resident_bytes() + (mode == QMode::Full ? q.m.fine_bytes() : 0);
                std::printf("   n=%2d %-6s %7.3f ms  %6.1f GB/s of weights\n", n, mode == QMode::Full ? "full" : "coarse", ms,
                            bytes / (ms * 1e-3) / 1e9);
            }
        }
    }
}
