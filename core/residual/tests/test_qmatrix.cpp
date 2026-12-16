// Fast kernel tests: SIMD layout, accuracy against a float reference, bit-exactness across batch sizes,
// and full == "coarse + residual" regardless of where the fine bytes live.
#include "dmsi/qmatrix.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #c << "\n"; \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace dmsi;

static std::vector<float> randn(size_t n, unsigned seed, float sd) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) n += (a[i] - b[i]) * (a[i] - b[i]), d += b[i] * b[i];
    return std::sqrt(n / d);
}

static std::vector<const uint8_t*> table(const QMatrixData& q) {
    std::vector<const uint8_t*> t;
    for (auto& x : q.tiles) t.push_back(x.data());
    return t;
}

static void test_pack() {
    std::mt19937 g(1);
    for (int bits = 1; bits <= 8; ++bits) {
        uint8_t v[64], out[64], buf[64] = {};
        for (auto& x : v) x = uint8_t(g() & ((1u << bits) - 1));
        pack_block(v, bits, buf);
        unpack_block(buf, bits, out);
        CHECK(std::memcmp(v, out, 64) == 0);
    }
    std::cout << "[PASS] pack/unpack bit planes 1..8 bits\n";
}

// reference: dequantize rows (rotated basis), rotate x, float dot
static std::vector<float> reference(const QMatrixData& q, const std::vector<float>& X, int n, bool full) {
    const QMatrix& m = q.m;
    auto tabs = table(q);
    std::vector<float> Y(size_t(n) * m.rows), row(m.cols), xr = X;
    if (m.rotated) fwht64(xr.data(), xr.size());
    for (int r = 0; r < m.rows; ++r) {
        dequant_row(m, r, full ? tabs.data() : nullptr, row.data());
        for (int t = 0; t < n; ++t) {
            double acc = 0;
            for (int i = 0; i < m.cols; ++i) acc += double(row[i]) * xr[size_t(t) * m.cols + i];
            Y[size_t(t) * m.rows + r] = float(acc);
        }
    }
    return Y;
}

static void test_kernel(int total, int coarse, int rows, int cols, int n, ThreadPool& pool) {
    auto W = randn(size_t(rows) * cols, 3, 0.02f);
    auto X = randn(size_t(n) * cols, 4, 1.0f);
    auto q = quantize_matrix(W.data(), rows, cols, total, coarse, true, &pool);
    auto tabs = table(q);
    auto xr = X;
    fwht64(xr.data(), xr.size());
    ActQ a;
    quantize_act(xr.data(), n, cols, a);
    std::vector<float> yc(size_t(n) * rows), yf(size_t(n) * rows);
    qmatmul(q.m, a, yc.data(), QMode::Coarse, nullptr, pool);
    qmatmul(q.m, a, yf.data(), q.m.fine_bits ? QMode::Full : QMode::Coarse, tabs.data(), pool);
    double ec = rel(yc, reference(q, X, n, false)), ef = rel(yf, reference(q, X, n, true));
    CHECK(ec < 0.02 && ef < 0.02);  // int8 activation error only

    // vs the original float weights: full precision is much closer than coarse
    std::vector<float> yo(size_t(n) * rows);
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int i = 0; i < cols; ++i) acc += double(W[size_t(r) * cols + i]) * X[size_t(t) * cols + i];
            yo[size_t(t) * rows + r] = float(acc);
        }
    double oc = rel(yc, yo), of = rel(yf, yo);
    if (q.m.fine_bits) CHECK(of < oc * 0.7);

    // bit-exact: batch of n == n single-token calls
    for (int t = 0; t < n; ++t) {
        ActQ a1;
        quantize_act(xr.data() + size_t(t) * cols, 1, cols, a1);
        std::vector<float> y1(rows);
        qmatmul(q.m, a1, y1.data(), q.m.fine_bits ? QMode::Full : QMode::Coarse, tabs.data(), pool);
        CHECK(std::memcmp(y1.data(), yf.data() + size_t(t) * rows, rows * sizeof(float)) == 0);
    }
    // bit-exact: fine tiles copied elsewhere (as a streamer would) give identical output
    if (q.m.fine_bits) {
        std::vector<std::vector<uint8_t>> copy = q.tiles;
        std::vector<const uint8_t*> t2;
        for (auto& c : copy) t2.push_back(c.data());
        std::vector<float> y2(size_t(n) * rows);
        qmatmul(q.m, a, y2.data(), QMode::Full, t2.data(), pool);
        CHECK(std::memcmp(y2.data(), yf.data(), y2.size() * sizeof(float)) == 0);
    }
    std::cout << "[PASS] qmatmul " << total << "=" << coarse << "+" << total - coarse << " " << rows << "x" << cols
              << " n=" << n << "  err vs float weights: coarse " << oc << ", full " << of << "\n";
}

int main() {
    ThreadPool pool(4);
    test_pack();
    test_kernel(4, 3, 300, 256, 5, pool);
    test_kernel(4, 2, 128, 512, 1, pool);
    test_kernel(8, 3, 96, 192, 7, pool);
    test_kernel(8, 4, 64, 128, 70, pool);  // more tokens than one accumulator batch
    test_kernel(6, 6, 100, 256, 3, pool);  // no fine part (lm_head style)
    std::cout << "All qmatrix tests passed.\n";
}
