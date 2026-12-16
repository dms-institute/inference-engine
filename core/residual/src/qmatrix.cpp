#include "dmsi/qmatrix.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dmsi {

// ------------------------------------------------------------------ fp16
float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, out;
    if (e == 0) {
        if (m == 0) out = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; out = s | (e << 23) | (m << 13); }
    } else if (e == 31) out = s | 0x7f800000u | (m << 13);
    else out = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &out, 4); return f;
#endif
}

uint16_t f32_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
    if (e < 103) return uint16_t(s);
    if (e > 142) return uint16_t(s | 0x7c00);
    if (e < 113) { m |= 0x800000; return uint16_t(s | (m >> (126 - e))); }
    return uint16_t(s | ((e - 112) << 10) | (m >> 13));
#endif
}

// ------------------------------------------------------------------ layout
int default_rows_per_tile(int fine_bits) {
    if (fine_bits <= 0) return 0;
    return int(65536 / block_bytes(fine_bits));
}

size_t QMatrix::fine_tile_bytes(int rb) const {
    int r0 = rb * rows_per_tile;
    return size_t(std::min(rows_per_tile, rows - r0)) * block_bytes(fine_bits);
}

// planes of width 4, 2, 1 from the LSB
static int planes(int bits, int* w) {
    int n = 0;
    while (bits >= 4) w[n++] = 4, bits -= 4;
    if (bits >= 2) w[n++] = 2, bits -= 2;
    if (bits >= 1) w[n++] = 1;
    return n;
}

void pack_block(const uint8_t* v, int bits, uint8_t* out) {
    int w[8], np = planes(bits, w), shift = 0;
    for (int p = 0; p < np; ++p) {
        uint8_t m = uint8_t((1 << w[p]) - 1);
        auto val = [&](int i) { return uint8_t((v[i] >> shift) & m); };
        if (w[p] == 4) {
            for (int i = 0; i < 32; ++i) out[i] = uint8_t(val(i) | (val(i + 32) << 4));
            out += 32;
        } else if (w[p] == 2) {
            for (int i = 0; i < 16; ++i)
                out[i] = uint8_t(val(i) | (val(i + 16) << 2) | (val(i + 32) << 4) | (val(i + 48) << 6));
            out += 16;
        } else {
            for (int i = 0; i < 8; ++i) {
                uint8_t b = 0;
                for (int j = 0; j < 8; ++j) b |= uint8_t(val(i + 8 * j) << j);
                out[i] = b;
            }
            out += 8;
        }
        shift += w[p];
    }
}

void unpack_block(const uint8_t* in, int bits, uint8_t* v) {
    int w[8], np = planes(bits, w), shift = 0;
    std::memset(v, 0, kQGroup);
    for (int p = 0; p < np; ++p) {
        if (w[p] == 4) {
            for (int i = 0; i < 32; ++i) v[i] |= uint8_t((in[i] & 15) << shift), v[i + 32] |= uint8_t((in[i] >> 4) << shift);
            in += 32;
        } else if (w[p] == 2) {
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 4; ++j) v[i + 16 * j] |= uint8_t(((in[i] >> (2 * j)) & 3) << shift);
            in += 16;
        } else {
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 8; ++j) v[i + 8 * j] |= uint8_t(((in[i] >> j) & 1) << shift);
            in += 8;
        }
        shift += w[p];
    }
}

void fwht64(float* x, size_t n) {
    for (size_t b = 0; b < n; b += kQGroup) {
        float* v = x + b;
        for (int h = 1; h < kQGroup; h <<= 1)
            for (int i = 0; i < kQGroup; i += h << 1)
                for (int j = i; j < i + h; ++j) {
                    float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < kQGroup; ++i) v[i] *= 0.125f;
    }
}

// ------------------------------------------------------------------ quantization
QMatrixData quantize_matrix(const float* w, int rows, int cols, int total_bits, int coarse_bits, bool rotate,
                            ThreadPool* pool, int steps) {
    assert(cols % kQGroup == 0 && total_bits <= 8 && coarse_bits >= 1 && coarse_bits <= total_bits);
    QMatrixData d;
    QMatrix& m = d.m;
    m.rows = rows, m.cols = cols, m.coarse_bits = coarse_bits, m.fine_bits = total_bits - coarse_bits;
    m.rotated = rotate;
    m.rows_per_tile = default_rows_per_tile(m.fine_bits);
    const int G = m.groups(), fb = m.fine_bits, levels = (1 << total_bits) - 1;
    const size_t cb = block_bytes(coarse_bits), fbb = block_bytes(fb);
    d.scale.resize(size_t(rows) * G);
    d.zero.resize(size_t(rows) * G);
    d.coarse.resize(size_t(rows) * G * cb);
    if (fb) {
        d.tiles.resize(size_t(G) * m.row_blocks());
        for (int g = 0; g < G; ++g)
            for (int rb = 0; rb < m.row_blocks(); ++rb) d.tiles[size_t(g) * m.row_blocks() + rb].resize(m.fine_tile_bytes(rb));
    }
    auto work = [&](int64_t r0, int64_t r1) {
        std::vector<float> row(cols);
        uint8_t q[kQGroup], hi[kQGroup], lo[kQGroup];
        for (int64_t r = r0; r < r1; ++r) {
            std::memcpy(row.data(), w + size_t(r) * cols, cols * sizeof(float));
            if (rotate) fwht64(row.data(), cols);
            for (int g = 0; g < G; ++g) {
                const float* v = row.data() + size_t(g) * kQGroup;
                float mn = *std::min_element(v, v + kQGroup), mx = *std::max_element(v, v + kQGroup);
                float best = std::numeric_limits<float>::infinity(), bs = 1.f, bz = mn;
                for (int st = 0; st < steps; ++st) {
                    float t = 1.0f - 0.4f * st / float(std::max(1, steps - 1)), mid = 0.5f * (mn + mx);
                    // scales are stored as fp16: search over the values we can actually store
                    float l = fp16_to_f32(f32_to_fp16(mid + (mn - mid) * t));
                    float s = fp16_to_f32(f32_to_fp16(std::max((mid + (mx - mid) * t - l) / levels, 1e-8f)));
                    if (s <= 0.f) continue;
                    float err = 0.f;
                    for (int i = 0; i < kQGroup; ++i) {
                        float c = std::clamp(std::nearbyint((v[i] - l) / s), 0.f, float(levels));
                        float e = l + s * c - v[i];
                        err += e * e;
                    }
                    if (err < best) best = err, bs = s, bz = l;
                }
                for (int i = 0; i < kQGroup; ++i) {
                    q[i] = uint8_t(std::clamp(std::nearbyint((v[i] - bz) / bs), 0.f, float(levels)));
                    hi[i] = uint8_t(q[i] >> fb);
                    lo[i] = uint8_t(fb ? q[i] & ((1 << fb) - 1) : 0);
                }
                size_t gi = size_t(r) * G + g;
                d.scale[gi] = f32_to_fp16(bs);
                d.zero[gi] = f32_to_fp16(bz);
                pack_block(hi, coarse_bits, d.coarse.data() + gi * cb);
                if (fb) {
                    auto& tile = d.tiles[size_t(g) * m.row_blocks() + r / m.rows_per_tile];
                    pack_block(lo, fb, tile.data() + size_t(r % m.rows_per_tile) * fbb);
                }
            }
        }
    };
    if (pool) pool->parallel_for(rows, 16, work);
    else work(0, rows);
    d.bind();
    return d;
}

void dequant_row(const QMatrix& m, int r, const uint8_t* const* tiles, float* out) {
    const int G = m.groups(), fb = m.fine_bits;
    const float centre = fb ? ((1 << fb) - 1) * 0.5f : 0.f;
    uint8_t hi[kQGroup], lo[kQGroup];
    for (int g = 0; g < G; ++g) {
        size_t gi = size_t(r) * G + g;
        unpack_block(m.coarse + gi * block_bytes(m.coarse_bits), m.coarse_bits, hi);
        float s = fp16_to_f32(m.scale[gi]), z = fp16_to_f32(m.zero[gi]);
        if (tiles && fb) {
            const uint8_t* t = tiles[size_t(g) * m.row_blocks() + r / m.rows_per_tile];
            unpack_block(t + size_t(r % m.rows_per_tile) * block_bytes(fb), fb, lo);
            for (int i = 0; i < kQGroup; ++i) out[g * kQGroup + i] = z + s * float((hi[i] << fb) | lo[i]);
        } else {
            for (int i = 0; i < kQGroup; ++i) out[g * kQGroup + i] = z + s * (float(hi[i] << fb) + centre);
        }
    }
}

// ------------------------------------------------------------------ activations
void quantize_act(const float* X, int n, int cols, ActQ& a) {
    const int G = cols / kQGroup;
    a.n = n, a.cols = cols;
    a.q.resize(size_t(n) * cols);
    a.d.resize(size_t(n) * G);
    a.s.resize(size_t(n) * G);
    for (int t = 0; t < n; ++t)
        for (int g = 0; g < G; ++g) {
            const float* x = X + size_t(t) * cols + g * kQGroup;
            float amax = 0.f;
            for (int i = 0; i < kQGroup; ++i) amax = std::max(amax, std::fabs(x[i]));
            float d = amax / 127.f, inv = d > 0 ? 1.f / d : 0.f;
            int8_t* q = a.q.data() + size_t(t) * cols + g * kQGroup;
            int32_t s = 0;
            for (int i = 0; i < kQGroup; ++i) {
                q[i] = int8_t(std::nearbyint(x[i] * inv));
                s += q[i];
            }
            a.d[size_t(t) * G + g] = d;
            a.s[size_t(t) * G + g] = s;
        }
}

// ------------------------------------------------------------------ kernels
#if defined(__AVX2__)
namespace {

struct Planes {
    __m256i lo[4], hi[4];  // values 0..31 and 32..63 of each plane
    int shift[4];
    int n = 0;
};

inline void load_planes(const uint8_t* p, int bits, Planes& P) {
    int w[8], np = planes(bits, w), shift = 0;
    P.n = np;
    const __m256i m4 = _mm256_set1_epi8(15), m2 = _mm256_set1_epi8(3), one = _mm256_set1_epi8(1);
    for (int k = 0; k < np; ++k) {
        P.shift[k] = shift;
        if (w[k] == 4) {
            __m256i b = _mm256_loadu_si256((const __m256i*)p);
            P.lo[k] = _mm256_and_si256(b, m4);
            P.hi[k] = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
            p += 32;
        } else if (w[k] == 2) {
            __m128i b = _mm_loadu_si128((const __m128i*)p);
            __m256i a = _mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 2), 1);
            __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_srli_epi16(b, 4)), _mm_srli_epi16(b, 6), 1);
            P.lo[k] = _mm256_and_si256(a, m2);
            P.hi[k] = _mm256_and_si256(c, m2);
            p += 16;
        } else {
            uint64_t u;
            std::memcpy(&u, p, 8);
            __m256i x = _mm256_set1_epi64x((long long)u);
            const __m256i ml = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4,
                                                8, 8, 8, 8, 8, 8, 8, 8);
            const __m256i mh = _mm256_slli_epi16(ml, 4);
            P.lo[k] = _mm256_min_epu8(_mm256_and_si256(x, ml), one);
            P.hi[k] = _mm256_min_epu8(_mm256_and_si256(x, mh), one);
            p += 8;
        }
        shift += w[k];
    }
}

inline __m256i dot_u8s8(__m256i acc, __m256i u, __m256i s) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

// sum over planes of (plane . x) << shift, as 8 int32 lanes
inline __m256i planes_dot(const Planes& P, __m256i xa, __m256i xb) {
    __m256i total = _mm256_setzero_si256();
    for (int k = 0; k < P.n; ++k) {
        __m256i acc = dot_u8s8(_mm256_setzero_si256(), P.lo[k], xa);
        acc = dot_u8s8(acc, P.hi[k], xb);
        total = _mm256_add_epi32(total, _mm256_slli_epi32(acc, P.shift[k]));
    }
    return total;
}

inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// ---- compile-time specialized kernels: planes are merged into one byte per weight, then a single
// u8 x s8 dot per 32 weights. Values stay < 2^bits, so VNNI (no saturation) handles up to 8 bits;
// the maddubs fallback is exact up to 7 bits.
template <int W>
inline void unpack_w(const uint8_t* p, __m256i& lo, __m256i& hi) {
    if constexpr (W == 4) {
        const __m256i m4 = _mm256_set1_epi8(15);
        __m256i b = _mm256_loadu_si256((const __m256i*)p);
        lo = _mm256_and_si256(b, m4);
        hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
    } else if constexpr (W == 2) {
        const __m256i m2 = _mm256_set1_epi8(3);
        __m128i b = _mm_loadu_si128((const __m128i*)p);
        lo = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 2), 1), m2);
        hi = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_srli_epi16(b, 4)), _mm_srli_epi16(b, 6), 1), m2);
    } else {
        uint64_t u;
        std::memcpy(&u, p, 8);
        const __m256i x = _mm256_set1_epi64x((long long)u);
        const __m256i ml = _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8,
                                            8, 8, 8, 8, 8);
        const __m256i mh = _mm256_slli_epi16(ml, 4), one = _mm256_set1_epi8(1);
        lo = _mm256_min_epu8(_mm256_and_si256(x, ml), one);
        hi = _mm256_min_epu8(_mm256_and_si256(x, mh), one);
    }
}

// a byte per weight, values < 2^B
template <int B>
inline void load_bits(const uint8_t* p, __m256i& lo, __m256i& hi) {
    constexpr int W0 = B >= 4 ? 4 : (B >= 2 ? 2 : 1);
    unpack_w<W0>(p, lo, hi);
    if constexpr (B > W0) {
        __m256i l2, h2;
        load_bits<B - W0>(p + block_bytes(W0), l2, h2);
        lo = _mm256_or_si256(lo, _mm256_slli_epi16(l2, W0));
        hi = _mm256_or_si256(hi, _mm256_slli_epi16(h2, W0));
    }
}

template <int CB, int FB, bool FULL>
void kernel_rows(const QMatrix& m, const ActQ& x, float* Y, const uint8_t* const* tiles, int64_t r0, int64_t r1) {
    constexpr size_t cbb = size_t(kQGroup) * CB / 8, fbb = size_t(kQGroup) * FB / 8;
    constexpr float pow_f = float(1 << FB), centre = FB ? ((1 << FB) - 1) * 0.5f : 0.f;
    const int G = m.groups(), n = x.n, rb_count = m.row_blocks();
    constexpr int kMaxT = 32;
    __m256 accv[kMaxT];
    float accs[kMaxT];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* tile_row = nullptr;
        for (int tb = 0; tb < n; tb += kMaxT) {
            const int nt = std::min(kMaxT, n - tb);
            for (int t = 0; t < nt; ++t) accv[t] = _mm256_setzero_ps(), accs[t] = 0.f;
            const uint8_t* cp = m.coarse + size_t(r) * G * cbb;
            const uint16_t* sp = m.scale + size_t(r) * G;
            const uint16_t* zp = m.zero + size_t(r) * G;
            for (int g = 0; g < G; ++g, cp += cbb) {
                __m256i lo, hi;
                load_bits<CB>(cp, lo, hi);
                if constexpr (FULL) {
                    tile_row = tiles[size_t(g) * rb_count + r / m.rows_per_tile] + size_t(r % m.rows_per_tile) * fbb;
                    __m256i fl, fh;
                    load_bits<FB>(tile_row, fl, fh);
                    lo = _mm256_or_si256(_mm256_slli_epi16(lo, FB), fl);
                    hi = _mm256_or_si256(_mm256_slli_epi16(hi, FB), fh);
                }
                const float s = fp16_to_f32(sp[g]), z = fp16_to_f32(zp[g]);
                const float wmul = FULL ? s : s * pow_f, zadd = FULL ? z : z + s * centre;
                const int8_t* xq = x.q.data() + size_t(tb) * m.cols + size_t(g) * kQGroup;
                const float* dxp = x.d.data() + size_t(tb) * G + g;
                const int32_t* sxp = x.s.data() + size_t(tb) * G + g;
                for (int t = 0; t < nt; ++t, xq += m.cols, dxp += G, sxp += G) {
                    const __m256i xa = _mm256_loadu_si256((const __m256i*)xq);
                    const __m256i xb = _mm256_loadu_si256((const __m256i*)(xq + 32));
                    const __m256i i32 = dot_u8s8(dot_u8s8(_mm256_setzero_si256(), lo, xa), hi, xb);
                    const float dx = *dxp;
                    accv[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i32), _mm256_set1_ps(dx * wmul), accv[t]);
                    accs[t] += dx * zadd * float(*sxp);
                }
            }
            for (int t = 0; t < nt; ++t) Y[size_t(tb + t) * m.rows + r] = hsum(accv[t]) + accs[t];
        }
    }
}

using KernelFn = void (*)(const QMatrix&, const ActQ&, float*, const uint8_t* const*, int64_t, int64_t);

template <int CB, int FB>
KernelFn pick_full(bool full) { return full ? kernel_rows<CB, FB, true> : kernel_rows<CB, FB, false>; }

KernelFn pick_kernel(int cb, int fb, bool full) {
#if !defined(__AVXVNNI__)
    if (cb + (full ? fb : 0) > 7) return nullptr;  // maddubs would saturate
#endif
    switch (cb * 16 + fb) {
        case 3 * 16 + 1: return pick_full<3, 1>(full);
        case 2 * 16 + 2: return pick_full<2, 2>(full);
        case 2 * 16 + 1: return pick_full<2, 1>(full);
        case 3 * 16 + 2: return pick_full<3, 2>(full);
        case 4 * 16 + 4: return pick_full<4, 4>(full);
        case 3 * 16 + 5: return pick_full<3, 5>(full);
        case 4 * 16 + 0: return kernel_rows<4, 0, false>;
        case 6 * 16 + 0: return kernel_rows<6, 0, false>;
        case 8 * 16 + 0: return kernel_rows<8, 0, false>;
        default: return nullptr;
    }
}

}  // namespace
#endif

void qmatmul(const QMatrix& m, const ActQ& x, float* Y, QMode mode, const uint8_t* const* tiles, ThreadPool& pool) {
    const int G = m.groups(), n = x.n, fb = m.fine_bits;
    const bool full = mode == QMode::Full && fb > 0;
    if (mode == QMode::Full && fb > 0 && !tiles) { assert(false && "full mode needs fine tiles"); }
#if defined(__AVX2__)
    if (KernelFn k = pick_kernel(m.coarse_bits, fb, full)) {
        pool.parallel_for(m.rows, n > 4 ? 4 : 16, [&](int64_t r0, int64_t r1) { k(m, x, Y, tiles, r0, r1); });
        return;
    }
#endif
    const float pow_f = float(1 << fb), centre = fb ? ((1 << fb) - 1) * 0.5f : 0.f;
    const size_t cb = block_bytes(m.coarse_bits), fbb = block_bytes(fb);
    const int rb_count = m.row_blocks();
    const int64_t chunk = n > 4 ? 4 : 16;

    pool.parallel_for(m.rows, chunk, [&](int64_t r0, int64_t r1) {
#if defined(__AVX2__)
        constexpr int kMaxT = 64;
        __m256 accv[kMaxT];
        float accs[kMaxT];
        for (int64_t r = r0; r < r1; ++r) {
            for (int tb = 0; tb < n; tb += kMaxT) {  // tokens in batches of 64
                const int nt = std::min(kMaxT, n - tb);
                for (int t = 0; t < nt; ++t) accv[t] = _mm256_setzero_ps(), accs[t] = 0.f;
                const uint8_t* tile_base = nullptr;
                for (int g = 0; g < G; ++g) {
                    const size_t gi = size_t(r) * G + g;
                    const float s = fp16_to_f32(m.scale[gi]), z = fp16_to_f32(m.zero[gi]);
                    Planes C, F;
                    load_planes(m.coarse + gi * cb, m.coarse_bits, C);
                    if (full) {
                        tile_base = tiles[size_t(g) * rb_count + r / m.rows_per_tile];
                        load_planes(tile_base + size_t(r % m.rows_per_tile) * fbb, fb, F);
                    }
                    for (int t = 0; t < nt; ++t) {
                        const int tt = tb + t;
                        const int8_t* xq = x.q.data() + size_t(tt) * m.cols + g * kQGroup;
                        const __m256i xa = _mm256_loadu_si256((const __m256i*)xq);
                        const __m256i xb = _mm256_loadu_si256((const __m256i*)(xq + 32));
                        const float dx = x.d[size_t(tt) * G + g];
                        const float sx = float(x.s[size_t(tt) * G + g]);
                        __m256i ic = planes_dot(C, xa, xb);
                        accv[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ic), _mm256_set1_ps(dx * s * pow_f), accv[t]);
                        if (full) {
                            __m256i iff = planes_dot(F, xa, xb);
                            accv[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iff), _mm256_set1_ps(dx * s), accv[t]);
                            accs[t] += dx * z * sx;
                        } else {
                            accs[t] += dx * (z + s * centre) * sx;
                        }
                    }
                }
                for (int t = 0; t < nt; ++t) Y[size_t(tb + t) * m.rows + r] = hsum(accv[t]) + accs[t];
            }
        }
#else
        uint8_t hi[kQGroup], lo[kQGroup];
        for (int64_t r = r0; r < r1; ++r) {
            for (int t = 0; t < n; ++t) Y[size_t(t) * m.rows + r] = 0.f;
            for (int g = 0; g < G; ++g) {
                const size_t gi = size_t(r) * G + g;
                const float s = fp16_to_f32(m.scale[gi]), z = fp16_to_f32(m.zero[gi]);
                unpack_block(m.coarse + gi * cb, m.coarse_bits, hi);
                if (full) unpack_block(tiles[size_t(g) * rb_count + r / m.rows_per_tile] + size_t(r % m.rows_per_tile) * fbb, fb, lo);
                for (int t = 0; t < n; ++t) {
                    const int8_t* xq = x.q.data() + size_t(t) * m.cols + g * kQGroup;
                    int32_t ic = 0, iff = 0;
                    for (int i = 0; i < kQGroup; ++i) ic += hi[i] * xq[i], iff += full ? lo[i] * xq[i] : 0;
                    float dx = x.d[size_t(t) * G + g], sx = float(x.s[size_t(t) * G + g]);
                    float v = full ? (ic * pow_f + iff) : (ic * pow_f + centre * sx);
                    Y[size_t(t) * m.rows + r] += dx * (z * sx + s * v);
                }
            }
        }
#endif
    });
}

}  // namespace dmsi
