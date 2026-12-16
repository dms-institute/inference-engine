#include "dmsi/residual.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>

namespace dmsi::residual {

size_t Layout::fine_tile_bytes(int rb) const {
    int r0 = rb * row_block;
    int n = std::min(row_block, rows - r0);
    return size_t(n) * fine_group_bytes();
}

size_t Layout::resident_bytes() const {
    size_t g = size_t(rows) * groups();
    return g * coarse_group_bytes() + g * 2 * sizeof(uint16_t);
}

size_t Layout::streamed_bytes() const { return size_t(rows) * groups() * fine_group_bytes(); }

// ------------------------------------------------------------------ bit packing
void pack_codes(const uint8_t* codes, int n, int bits, uint8_t* out) {
    uint64_t acc = 0;
    int nb = 0;
    size_t o = 0;
    for (int i = 0; i < n; ++i) {
        acc |= uint64_t(codes[i]) << nb;
        nb += bits;
        while (nb >= 8) {
            out[o++] = uint8_t(acc);
            acc >>= 8;
            nb -= 8;
        }
    }
    if (nb > 0) out[o] = uint8_t(acc);
}

void unpack_codes(const uint8_t* in, int n, int bits, uint8_t* codes) {
    uint64_t acc = 0;
    int nb = 0;
    size_t p = 0;
    const uint8_t mask = uint8_t((1u << bits) - 1);
    for (int i = 0; i < n; ++i) {
        while (nb < bits) {
            acc |= uint64_t(in[p++]) << nb;
            nb += 8;
        }
        codes[i] = uint8_t(acc) & mask;
        acc >>= bits;
        nb -= bits;
    }
}

// ------------------------------------------------------------------ rotation
void fwht64_blocks(float* x, size_t n) {
    assert(n % kGroup == 0);
    const float norm = 1.0f / 8.0f;  // 1 / sqrt(64)
    for (size_t b = 0; b < n; b += kGroup) {
        float* v = x + b;
        for (int h = 1; h < kGroup; h <<= 1)
            for (int i = 0; i < kGroup; i += h << 1)
                for (int j = i; j < i + h; ++j) {
                    float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < kGroup; ++i) v[i] *= norm;
    }
}

void rotate_weight(float* w, int rows, int cols) {
    // (W H)[r, :] = H^T W[r, :]^T; the Hadamard matrix is symmetric, so rotate each row.
    for (int r = 0; r < rows; ++r) fwht64_blocks(w + size_t(r) * cols, cols);
}

// ------------------------------------------------------------------ quantization
void quantize_split(const float* w, const Layout& L, ResidentLayer& R, FineTiles& F) {
    assert(L.cols % kGroup == 0 && L.coarse_bits >= 1 && L.fine_bits() >= 1 && L.total_bits <= 8);
    const int G = L.groups();
    const int levels = (1 << L.total_bits) - 1;
    const int fb = L.fine_bits();
    R.layout = L;
    R.scale.assign(size_t(L.rows) * G, 0.f);
    R.zero.assign(size_t(L.rows) * G, 0.f);
    R.coarse.assign(size_t(L.rows) * G * L.coarse_group_bytes(), 0);
    F.tiles.assign(size_t(G) * L.row_blocks(), {});
    for (int g = 0; g < G; ++g)
        for (int rb = 0; rb < L.row_blocks(); ++rb)
            F.tiles[size_t(g) * L.row_blocks() + rb].assign(L.fine_tile_bytes(rb), 0);

    uint8_t q[kGroup], hi[kGroup], lo[kGroup];
    for (int r = 0; r < L.rows; ++r) {
        for (int g = 0; g < G; ++g) {
            const float* v = w + size_t(r) * L.cols + size_t(g) * kGroup;
            float mn = *std::min_element(v, v + kGroup), mx = *std::max_element(v, v + kGroup);
            float best = std::numeric_limits<float>::infinity(), bs = 1.f, bz = mn;
            for (int step = 0; step < 20; ++step) {  // shrink the range toward its centre: 1.0 .. 0.6
                float t = 1.0f - 0.4f * step / 19.0f, mid = 0.5f * (mn + mx);
                float l = mid + (mn - mid) * t, h = mid + (mx - mid) * t;
                float s = std::max((h - l) / levels, 1e-10f), err = 0.f;
                for (int i = 0; i < kGroup; ++i) {
                    float c = std::clamp(std::nearbyint((v[i] - l) / s), 0.f, float(levels));
                    float d = l + s * c - v[i];
                    err += d * d;
                }
                if (err < best) best = err, bs = s, bz = l;
            }
            for (int i = 0; i < kGroup; ++i) {
                q[i] = uint8_t(std::clamp(std::nearbyint((v[i] - bz) / bs), 0.f, float(levels)));
                hi[i] = uint8_t(q[i] >> fb);
                lo[i] = uint8_t(q[i] & ((1 << fb) - 1));
            }
            size_t gi = size_t(r) * G + g;
            R.scale[gi] = bs;
            R.zero[gi] = bz;
            pack_codes(hi, kGroup, L.coarse_bits, R.coarse.data() + gi * L.coarse_group_bytes());
            int rb = r / L.row_block, rr = r % L.row_block;
            auto& tile = F.tiles[size_t(g) * L.row_blocks() + rb];
            pack_codes(lo, kGroup, fb, tile.data() + size_t(rr) * L.fine_group_bytes());
        }
    }
}

std::vector<float> dequant_coarse(const ResidentLayer& R) {
    const Layout& L = R.layout;
    const int G = L.groups(), fb = L.fine_bits();
    const float centre = ((1 << fb) - 1) * 0.5f;
    std::vector<float> w(size_t(L.rows) * L.cols);
    uint8_t hi[kGroup];
    for (int r = 0; r < L.rows; ++r)
        for (int g = 0; g < G; ++g) {
            size_t gi = size_t(r) * G + g;
            unpack_codes(R.coarse.data() + gi * L.coarse_group_bytes(), kGroup, L.coarse_bits, hi);
            for (int i = 0; i < kGroup; ++i)
                w[size_t(r) * L.cols + g * kGroup + i] = R.zero[gi] + R.scale[gi] * (float(hi[i] << fb) + centre);
        }
    return w;
}

std::vector<float> dequant_full(const ResidentLayer& R, const FineTiles& F) {
    const Layout& L = R.layout;
    const int G = L.groups(), fb = L.fine_bits();
    std::vector<float> w(size_t(L.rows) * L.cols);
    uint8_t hi[kGroup], lo[kGroup];
    for (int r = 0; r < L.rows; ++r)
        for (int g = 0; g < G; ++g) {
            size_t gi = size_t(r) * G + g;
            unpack_codes(R.coarse.data() + gi * L.coarse_group_bytes(), kGroup, L.coarse_bits, hi);
            const auto& tile = F.at(L, g, r / L.row_block);
            unpack_codes(tile.data() + size_t(r % L.row_block) * L.fine_group_bytes(), kGroup, fb, lo);
            for (int i = 0; i < kGroup; ++i)
                w[size_t(r) * L.cols + g * kGroup + i] = R.zero[gi] + R.scale[gi] * float((hi[i] << fb) | lo[i]);
        }
    return w;
}

// ------------------------------------------------------------------ kernels
std::vector<float> group_sums(const float* X, int k, const Layout& L) {
    const int G = L.groups();
    std::vector<float> s(size_t(k) * G, 0.f);
    for (int t = 0; t < k; ++t)
        for (int g = 0; g < G; ++g) {
            const float* x = X + size_t(t) * L.cols + g * kGroup;
            s[size_t(t) * G + g] = std::accumulate(x, x + kGroup, 0.f);
        }
    return s;
}

void coarse_matmul(const ResidentLayer& R, const float* X, int k, const float* xsum, float* Y) {
    const Layout& L = R.layout;
    const int G = L.groups(), fb = L.fine_bits();
    const float centre = ((1 << fb) - 1) * 0.5f;
    uint8_t hi[kGroup];
    for (int r = 0; r < L.rows; ++r) {
        for (int t = 0; t < k; ++t) Y[size_t(t) * L.rows + r] = 0.f;
        for (int g = 0; g < G; ++g) {
            size_t gi = size_t(r) * G + g;
            unpack_codes(R.coarse.data() + gi * L.coarse_group_bytes(), kGroup, L.coarse_bits, hi);
            const float s = R.scale[gi], z = R.zero[gi];
            for (int t = 0; t < k; ++t) {  // weights unpacked once, used by all k tokens
                const float* x = X + size_t(t) * L.cols + g * kGroup;
                float dot = 0.f;
                for (int i = 0; i < kGroup; ++i) dot += float(hi[i]) * x[i];
                float xs = xsum[size_t(t) * G + g];
                Y[size_t(t) * L.rows + r] += z * xs + s * (float(1 << fb) * dot + centre * xs);
            }
        }
    }
}

void apply_fine_tile(const ResidentLayer& R, int g, int rb, const uint8_t* tile,
                     const float* X, int k, const float* xsum, float* Y) {
    const Layout& L = R.layout;
    const int G = L.groups(), fb = L.fine_bits();
    const float centre = ((1 << fb) - 1) * 0.5f;
    const int r0 = rb * L.row_block, r1 = std::min(L.rows, r0 + L.row_block);
    uint8_t lo[kGroup];
    for (int r = r0; r < r1; ++r) {
        unpack_codes(tile + size_t(r - r0) * L.fine_group_bytes(), kGroup, fb, lo);
        const float s = R.scale[size_t(r) * G + g];
        for (int t = 0; t < k; ++t) {
            const float* x = X + size_t(t) * L.cols + g * kGroup;
            float dot = 0.f;
            for (int i = 0; i < kGroup; ++i) dot += float(lo[i]) * x[i];
            Y[size_t(t) * L.rows + r] += s * (dot - centre * xsum[size_t(t) * G + g]);
        }
    }
}

void apply_all_fine(const ResidentLayer& R, const FineTiles& F, const float* X, int k,
                    const float* xsum, float* Y) {
    const Layout& L = R.layout;
    for (int g = 0; g < L.groups(); ++g)
        for (int rb = 0; rb < L.row_blocks(); ++rb)
            apply_fine_tile(R, g, rb, F.at(L, g, rb).data(), X, k, xsum, Y);
}

// ------------------------------------------------------------------ selective residual
std::vector<float> residual_group_energy(const ResidentLayer& R, const FineTiles& F) {
    const Layout& L = R.layout;
    const int G = L.groups(), fb = L.fine_bits();
    const float centre = ((1 << fb) - 1) * 0.5f;
    std::vector<float> e(G, 0.f);
    uint8_t lo[kGroup];
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < L.rows; ++r) {
            const auto& tile = F.at(L, g, r / L.row_block);
            unpack_codes(tile.data() + size_t(r % L.row_block) * L.fine_group_bytes(), kGroup, fb, lo);
            float s = R.scale[size_t(r) * G + g], acc = 0.f;
            for (int i = 0; i < kGroup; ++i) {
                float d = float(lo[i]) - centre;
                acc += d * d;
            }
            e[g] += s * s * acc;
        }
    return e;
}

std::vector<int> select_groups(const float* X, int k, const Layout& L, std::span<const float> energy, float frac) {
    const int G = L.groups();
    std::vector<float> score(G, 0.f);
    for (int g = 0; g < G; ++g) {
        float m = 0.f;
        for (int t = 0; t < k; ++t) {
            const float* x = X + size_t(t) * L.cols + g * kGroup;
            float a = 0.f;
            for (int i = 0; i < kGroup; ++i) a += x[i] * x[i];
            m = std::max(m, a);
        }
        score[g] = m * energy[g];
    }
    int n = std::clamp(int(std::ceil(frac * G)), 1, G);
    std::vector<int> idx(G);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) { return score[a] > score[b]; });
    idx.resize(n);
    std::sort(idx.begin(), idx.end());  // ascending: sequential reads for the streaming core
    return idx;
}

}  // namespace dmsi::residual
