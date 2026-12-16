#include "dmsi/residual.hpp"
#include "velocity/archive_format.hpp"
#include "velocity/streaming_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

using namespace dmsi::residual;

namespace {

std::vector<float> randn(size_t n, uint32_t seed, float sd = 1.f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// Y = X W^T, dense reference
std::vector<float> dense(const std::vector<float>& W, const std::vector<float>& X, int rows, int cols, int k) {
    std::vector<float> Y(size_t(k) * rows, 0.f);
    for (int t = 0; t < k; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int c = 0; c < cols; ++c) acc += double(W[size_t(r) * cols + c]) * X[size_t(t) * cols + c];
            Y[size_t(t) * rows + r] = float(acc);
        }
    return Y;
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) num += (a[i] - b[i]) * (a[i] - b[i]), den += b[i] * b[i];
    return std::sqrt(num / den);
}

void test_pack_roundtrip() {
    std::mt19937 g(1);
    for (int bits = 1; bits <= 8; ++bits) {
        uint8_t codes[kGroup], back[kGroup], buf[kGroup] = {};
        for (auto& c : codes) c = uint8_t(g() & ((1u << bits) - 1));
        pack_codes(codes, kGroup, bits, buf);
        unpack_codes(buf, kGroup, bits, back);
        CHECK(std::memcmp(codes, back, kGroup) == 0);
    }
    std::cout << "[PASS] test_pack_roundtrip\n";
}

void test_fwht_orthonormal() {
    auto x = randn(256, 2), y = x;
    fwht64_blocks(y.data(), y.size());
    double n0 = 0, n1 = 0;
    for (size_t i = 0; i < x.size(); ++i) n0 += x[i] * x[i], n1 += y[i] * y[i];
    CHECK(std::abs(n0 - n1) / n0 < 1e-5);  // preserves norm
    fwht64_blocks(y.data(), y.size());      // H is its own inverse
    for (size_t i = 0; i < x.size(); ++i) CHECK(std::abs(x[i] - y[i]) < 1e-5);
    std::cout << "[PASS] test_fwht_orthonormal\n";
}

// The split must be exact: coarse_matmul + all fine tiles == dense full-precision dequant.
void test_split_is_exact(int total, int coarse) {
    Layout L{.rows = 300, .cols = 256, .total_bits = total, .coarse_bits = coarse, .row_block = 128};
    auto W = randn(size_t(L.rows) * L.cols, 3, 0.02f);
    auto X = randn(size_t(5) * L.cols, 4);
    rotate_weight(W.data(), L.rows, L.cols);
    ResidentLayer R;
    FineTiles F;
    quantize_split(W.data(), L, R, F);

    const int k = 5;
    auto xs = group_sums(X.data(), k, L);
    std::vector<float> Yc(size_t(k) * L.rows), Yf;
    coarse_matmul(R, X.data(), k, xs.data(), Yc.data());
    CHECK(rel_err(Yc, dense(dequant_coarse(R), X, L.rows, L.cols, k)) < 1e-5);
    Yf = Yc;
    apply_all_fine(R, F, X.data(), k, xs.data(), Yf.data());
    auto ref_full = dense(dequant_full(R, F), X, L.rows, L.cols, k);
    CHECK(rel_err(Yf, ref_full) < 1e-5);

    // full precision tracks the original weight much better than the coarse draft
    auto ref_orig = dense(W, X, L.rows, L.cols, k);
    double e_full = rel_err(Yf, ref_orig), e_coarse = rel_err(Yc, ref_orig);
    CHECK(e_full < e_coarse / 2);
    std::cout << "[PASS] test_split_is_exact " << total << "=" << coarse << "+" << (total - coarse)
              << "  rel.err coarse " << e_coarse << "  full " << e_full << "\n";
}

// Batched verification reads each fine tile once for k tokens and must equal k single passes.
void test_batch_equals_single() {
    Layout L{.rows = 128, .cols = 192, .total_bits = 4, .coarse_bits = 2};
    auto W = randn(size_t(L.rows) * L.cols, 5, 0.02f);
    ResidentLayer R;
    FineTiles F;
    quantize_split(W.data(), L, R, F);
    const int k = 8;
    auto X = randn(size_t(k) * L.cols, 6);
    auto xs = group_sums(X.data(), k, L);
    std::vector<float> Yb(size_t(k) * L.rows);
    coarse_matmul(R, X.data(), k, xs.data(), Yb.data());
    apply_all_fine(R, F, X.data(), k, xs.data(), Yb.data());
    for (int t = 0; t < k; ++t) {
        std::vector<float> y(L.rows);
        const float* x = X.data() + size_t(t) * L.cols;
        auto s1 = group_sums(x, 1, L);
        coarse_matmul(R, x, 1, s1.data(), y.data());
        apply_all_fine(R, F, x, 1, s1.data(), y.data());
        for (int r = 0; r < L.rows; ++r) CHECK(std::abs(y[r] - Yb[size_t(t) * L.rows + r]) < 1e-5);
    }
    std::cout << "[PASS] test_batch_equals_single\n";
}

// Selective residual: activations concentrated in a few groups; fetching those groups only must
// recover most of the full-precision accuracy.
void test_selective_residual() {
    Layout L{.rows = 256, .cols = 1024, .total_bits = 4, .coarse_bits = 2};
    auto W = randn(size_t(L.rows) * L.cols, 7, 0.02f);
    ResidentLayer R;
    FineTiles F;
    quantize_split(W.data(), L, R, F);
    auto X = randn(L.cols, 8, 0.05f);
    for (int g : {1, 5, 9}) for (int i = 0; i < kGroup; ++i) X[g * kGroup + i] *= 40.f;  // outlier groups
    auto xs = group_sums(X.data(), 1, L);
    std::vector<float> Yc(L.rows);
    coarse_matmul(R, X.data(), 1, xs.data(), Yc.data());
    auto Yfull = Yc, Ysel = Yc;
    apply_all_fine(R, F, X.data(), 1, xs.data(), Yfull.data());
    auto energy = residual_group_energy(R, F);
    auto groups = select_groups(X.data(), 1, L, energy, 0.25f);
    CHECK(groups.size() == 4);
    for (int g : {1, 5, 9}) CHECK(std::find(groups.begin(), groups.end(), g) != groups.end());
    for (int g : groups) apply_fine_tile(R, g, 0, F.at(L, g, 0).data(), X.data(), 1, xs.data(), Ysel.data());
    double e_coarse = rel_err(Yc, Yfull), e_sel = rel_err(Ysel, Yfull);
    CHECK(e_sel < 0.35 * e_coarse);
    std::cout << "[PASS] test_selective_residual  25% of residual: error vs full " << e_sel
              << " (coarse only " << e_coarse << ")\n";
}

// End to end through the four-tier core: fine tiles live in a VPAK archive on "HDD", stream
// through SSD cache and RAM, and the verifier applies them straight from the leased tile memory.
void test_streamed_verification() {
    Layout L{.rows = 4096, .cols = 512, .total_bits = 4, .coarse_bits = 2, .row_block = 4096};
    CHECK(L.fine_tile_bytes(0) == velocity::kTileSize);  // exactly one 64 KB tile per input group
    auto W = randn(size_t(L.rows) * L.cols, 9, 0.02f);
    ResidentLayer R;
    FineTiles F;
    quantize_split(W.data(), L, R, F);

    const std::string vpak = "/tmp/dmsi_residual_test_" + std::to_string(::getpid()) + ".vpak";
    const std::string ssd = vpak + ".ssd";
    const velocity::AssetId layer_id = 7;
    {
        velocity::VpakWriter w(vpak);
        for (int g = 0; g < L.groups(); ++g) {
            const auto& t = F.at(L, g, 0);
            CHECK(w.add_tile({layer_id, velocity::TileIndex(g)}, t.data(), t.size(), velocity::CompressionCodec::Zstd, 3));
        }
        CHECK(w.finalize());
    }
    velocity::StreamingEngineConfig cfg;
    cfg.ram_pool_bytes = 16 * velocity::kTileSize;
    cfg.vram_pool_bytes = 4 * velocity::kTileSize;
    cfg.ssd_cache.cache_file_path = ssd;
    cfg.ssd_cache.max_capacity_bytes = 16 * velocity::kTileSize;
    cfg.ssd_cache.remove_on_close = true;
    {
        velocity::StreamingEngine eng(cfg);
        CHECK(eng.mount_archive(vpak));
        const int k = 4;
        auto X = randn(size_t(k) * L.cols, 10);
        auto xs = group_sums(X.data(), k, L);
        std::vector<float> Ylocal(size_t(k) * L.rows), Ystream;
        coarse_matmul(R, X.data(), k, xs.data(), Ylocal.data());
        Ystream = Ylocal;
        apply_all_fine(R, F, X.data(), k, xs.data(), Ylocal.data());

        std::vector<velocity::TileRequest> reqs;
        for (int g = 0; g < L.groups(); ++g)
            reqs.push_back({{layer_id, velocity::TileIndex(g)}, velocity::Priority::High, velocity::StorageTier::Ram});
        auto futs = eng.submit_batch(reqs);
        for (int g = 0; g < L.groups(); ++g) {
            auto lease = futs[g].get();
            CHECK(lease.ok());
            CHECK(lease.size() == L.fine_tile_bytes(0));
            apply_fine_tile(R, g, 0, lease.data(), X.data(), k, xs.data(), Ystream.data());
        }
        CHECK(rel_err(Ystream, Ylocal) < 1e-6);
        auto st = eng.stats();
        CHECK(st.hdd_reads == uint64_t(L.groups()));
        std::cout << "[PASS] test_streamed_verification  " << L.groups() << " residual tiles via HDD->RAM, "
                  << "zstd'd archive " << st.hdd_bytes_read / 1024 << " KB for " << L.streamed_bytes() / 1024
                  << " KB of residual\n";
    }
    ::unlink(vpak.c_str());
}

}  // namespace

int main() {
    test_pack_roundtrip();
    test_fwht_orthonormal();
    test_split_is_exact(4, 2);
    test_split_is_exact(4, 3);
    test_split_is_exact(8, 3);
    test_batch_equals_single();
    test_selective_residual();
    test_streamed_verification();
    std::cout << "All residual tests passed.\n";
    return 0;
}
