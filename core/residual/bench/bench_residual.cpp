// Bytes and time for draft vs. verification passes on one 4096 x 4096 layer (reference scalar CPU
// kernels: the absolute speeds are not representative of GPU kernels; the byte counts are exact).
#include "dmsi/residual.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace dmsi::residual;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    for (auto [tot, co] : {std::pair{4, 2}, std::pair{4, 3}, std::pair{8, 3}}) {
        Layout L{.rows = n, .cols = n, .total_bits = tot, .coarse_bits = co};
        std::mt19937 g(1);
        std::normal_distribution<float> d(0.f, 0.02f);
        std::vector<float> W(size_t(n) * n);
        for (auto& w : W) w = d(g);
        ResidentLayer R;
        FineTiles F;
        quantize_split(W.data(), L, R, F);
        std::printf("%d=%d+%d  resident %.1f MB, streamed residual %.1f MB (%.2f bits/weight)\n", tot, co, tot - co,
                    L.resident_bytes() / 1e6, L.streamed_bytes() / 1e6, 8.0 * L.streamed_bytes() / (double(n) * n));
        for (int k : {1, 4, 8, 16}) {
            std::vector<float> X(size_t(k) * n), Y(size_t(k) * n);
            for (auto& x : X) x = d(g) * 50;
            auto xs = group_sums(X.data(), k, L);
            auto t0 = clk::now();
            coarse_matmul(R, X.data(), k, xs.data(), Y.data());
            auto t1 = clk::now();
            apply_all_fine(R, F, X.data(), k, xs.data(), Y.data());
            auto t2 = clk::now();
            double ms_c = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double ms_f = std::chrono::duration<double, std::milli>(t2 - t1).count();
            std::printf("   k=%2d  coarse %7.2f ms   residual %7.2f ms   residual bytes per token %.2f MB\n", k, ms_c,
                        ms_f, L.streamed_bytes() / 1e6 / k);
        }
    }
}
