#pragma once
// Residual self-speculation (RSS): packed weight format and reference CPU kernels.
//
// Every linear weight W [rows x cols] is quantized at `total_bits` per weight, in groups of 64
// along the input dimension, after a block-64 Hadamard rotation of that dimension. Each code q is
// split into bit planes:
//     coarse = q >> fine_bits          (resident: VRAM, or RAM on an iGPU)
//     fine   = q & ((1 << fine_bits) - 1)   (streamed from RAM / SSD / HDD, only for verification)
//
// Coarse weights are dequantized at the centre of their bin, so the full matmul splits exactly:
//     W_full x = W_coarse x + R x,   R[r, i] = scale[r, g] * (fine[r, i] - c),   c = (2^fine_bits - 1) / 2
// Per group, R x = scale * (sum_i fine_i x_i - c * sum_i x_i). The verifier needs only the fine bits,
// plus scales that are already resident. Coarse weights are read once and serve both the draft and
// the verification pass.
//
// Fine bits are stored in tiles of (input group j, block of rows). Tiles are at most 64 KB, so
// they flow through the four-tier streaming core (core/tiered) unchanged, and the verifier can
// fetch only the input groups that matter for the current activations ("selective residual").

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace dmsi::residual {

inline constexpr int kGroup = 64;

struct Layout {
    int rows = 0;
    int cols = 0;            // multiple of 64
    int total_bits = 4;      // full precision of the verifier, e.g. 4 or 8
    int coarse_bits = 2;     // resident draft precision
    int row_block = 2048;    // rows per fine tile (keeps tiles <= 64 KB for fine_bits <= 4)

    int fine_bits() const { return total_bits - coarse_bits; }
    int groups() const { return cols / kGroup; }
    int row_blocks() const { return (rows + row_block - 1) / row_block; }
    size_t coarse_group_bytes() const { return size_t(kGroup) * coarse_bits / 8; }
    size_t fine_group_bytes() const { return size_t(kGroup) * fine_bits() / 8; }
    size_t fine_tile_bytes(int rb) const;
    size_t resident_bytes() const;   // coarse plane + fp16 scale/zero (as stored on GPU)
    size_t streamed_bytes() const;   // all fine tiles
};

// Resident part of one layer.
struct ResidentLayer {
    Layout layout;
    std::vector<float> scale;          // [rows * groups]  (stored as fp16 on device)
    std::vector<float> zero;           // [rows * groups]
    std::vector<uint8_t> coarse;       // [rows * groups * coarse_group_bytes]
};

// Streamed part: fine_tiles[j * row_blocks + rb] holds rows [rb*row_block, ...) of input group j.
struct FineTiles {
    std::vector<std::vector<uint8_t>> tiles;
    const std::vector<uint8_t>& at(const Layout& L, int group, int rb) const {
        return tiles[size_t(group) * L.row_blocks() + rb];
    }
};

// ---- bit packing (LSB first; groups of 64 codes with bits in 1..8) ----
void pack_codes(const uint8_t* codes, int n, int bits, uint8_t* out);
void unpack_codes(const uint8_t* in, int n, int bits, uint8_t* codes);

// ---- rotation ----
// In-place orthonormal fast Walsh-Hadamard transform on each block of 64 values.
void fwht64_blocks(float* x, size_t n);
// Rotates the input dimension of W [rows x cols] (W <- W H). Then W_rot (H x) = W x.
void rotate_weight(float* w, int rows, int cols);

// ---- quantization ----
// Quantizes a (rotated) weight with group-wise asymmetric round-to-nearest and an MSE-optimal
// range search, then splits each code into coarse and fine bit planes.
void quantize_split(const float* w_rot, const Layout& L, ResidentLayer& resident, FineTiles& fine);

// Dense dequantized matrices for reference and testing (rotated basis).
std::vector<float> dequant_full(const ResidentLayer& r, const FineTiles& f);
std::vector<float> dequant_coarse(const ResidentLayer& r);

// ---- kernels (X is k tokens x cols, already rotated; Y is k x rows, row-major) ----
// Per-token, per-group sums of X, used by every kernel: xsum[t * groups + g].
std::vector<float> group_sums(const float* X, int k, const Layout& L);

// Y = X W_coarse^T. Draft pass, and the first half of a verification pass.
void coarse_matmul(const ResidentLayer& r, const float* X, int k, const float* xsum, float* Y);

// Y += X R_tile^T for one fine tile (input group j, row block rb). The tile's bytes are read once
// for all k tokens. This is what makes verifying k drafted tokens cost one residual read.
void apply_fine_tile(const ResidentLayer& r, int group, int rb, const uint8_t* tile,
                     const float* X, int k, const float* xsum, float* Y);

// Applies all tiles (full verifier).
void apply_all_fine(const ResidentLayer& r, const FineTiles& f, const float* X, int k,
                    const float* xsum, float* Y);

// ---- selective residual ----
// Static importance of each input group: E[x_g^2] * ||R[:, g]||^2 (from calibration activations).
// Here: residual column energy; multiply by activation energy on the caller side or use select_groups.
std::vector<float> residual_group_energy(const ResidentLayer& r, const FineTiles& f);

// Chooses the input groups whose residual is worth fetching for this verification batch:
// score_g = max_t ||X[t, g]||^2 * energy_g; returns the top ceil(frac * groups) groups.
std::vector<int> select_groups(const float* X, int k, const Layout& L,
                               std::span<const float> energy, float frac);

}  // namespace dmsi::residual
