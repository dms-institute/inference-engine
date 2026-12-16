#pragma once
// Fast packed coarse+fine weight matrices for the engine (AVX2 / AVX-VNNI, multithreaded).
//
// Layout of one quantized weight matrix W [rows x cols], groups of 64 along the input dim:
//   code q (total_bits) = (coarse << fine_bits) | fine
//   resident : fp16 scale + fp16 zero per (row, group); coarse block per (row, group)
//   fine     : tiles of (input group g, block of rows), fine block per row inside the tile
// A b-bit block is stored as SIMD-friendly bit planes of width 4, 2, 1 (LSB plane first),
// e.g. 3 bits = 2-bit plane + 1-bit plane, so unpacking is a few shifts and masks.
//
// Kernels compute Y[t, r] = sum_i W[r, i] X[t, i] for n tokens at once, with activations quantized
// to int8 per group of 64. Each weight block is unpacked once and reused for all n tokens.
//   Coarse mode: weights at the centre of their coarse bin (draft).
//   Full mode:   coarse + fine bits (verify / normal inference). Fine blocks come from a pointer
//                table, so they can live anywhere: resident memory, a streamed buffer, or a tier lease.
//                The arithmetic does not depend on where the bytes came from, so "full" results are
//                bit-identical whether the residual was resident or streamed.

#include "dmsi/threadpool.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace dmsi {

inline constexpr int kQGroup = 64;

inline size_t block_bytes(int bits) { return size_t(kQGroup) * bits / 8; }

struct QMatrix {
    int rows = 0, cols = 0;
    int coarse_bits = 4, fine_bits = 0;
    bool rotated = true;       // input dimension rotated by block-64 Hadamard
    int rows_per_tile = 0;     // fine tile height
    const uint16_t* scale = nullptr;   // fp16 [rows * groups]
    const uint16_t* zero = nullptr;    // fp16 [rows * groups]
    const uint8_t* coarse = nullptr;   // [rows * groups * block_bytes(coarse_bits)]

    int groups() const { return cols / kQGroup; }
    int row_blocks() const { return fine_bits ? (rows + rows_per_tile - 1) / rows_per_tile : 0; }
    int n_tiles() const { return groups() * row_blocks(); }
    size_t fine_tile_bytes(int rb) const;
    size_t resident_bytes() const { return size_t(rows) * groups() * (block_bytes(coarse_bits) + 4); }
    size_t fine_bytes() const { return size_t(rows) * groups() * block_bytes(fine_bits); }
};

// Owned storage for building matrices (converter, tests).
struct QMatrixData {
    QMatrix m;
    std::vector<uint16_t> scale, zero;
    std::vector<uint8_t> coarse;
    std::vector<std::vector<uint8_t>> tiles;  // [g * row_blocks + rb]
    void bind() { m.scale = scale.data(); m.zero = zero.data(); m.coarse = coarse.data(); }
};

// Rows per fine tile so a tile is at most 64 KB.
int default_rows_per_tile(int fine_bits);

// Quantize W (row-major, unrotated) into a QMatrix. Rotation is applied here when `rotate`.
QMatrixData quantize_matrix(const float* w, int rows, int cols, int total_bits, int coarse_bits,
                            bool rotate, ThreadPool* pool = nullptr, int search_steps = 12);

// Pack / unpack one 64-value block in the bit-plane layout.
void pack_block(const uint8_t* vals, int bits, uint8_t* out);
void unpack_block(const uint8_t* in, int bits, uint8_t* vals);

// Dequantize one row (in the rotated basis if m.rotated); fine == nullptr gives coarse-centre values.
void dequant_row(const QMatrix& m, int row, const uint8_t* const* fine_tiles, float* out);

// In-place orthonormal Walsh-Hadamard transform on each block of 64.
void fwht64(float* x, size_t n);

// int8 activations, per token per group.
struct ActQ {
    int n = 0, cols = 0;
    std::vector<int8_t> q;    // [n * cols]
    std::vector<float> d;     // [n * groups]
    std::vector<int32_t> s;   // [n * groups]  sum of q in the group
};
// Quantizes X [n x cols] (already rotated if the matrix is rotated).
void quantize_act(const float* X, int n, int cols, ActQ& out);

enum class QMode { Coarse, Full };

// Y [n x rows] = X W^T. In Full mode, fine_tiles[g * row_blocks + rb] points at each fine tile.
void qmatmul(const QMatrix& m, const ActQ& x, float* Y, QMode mode, const uint8_t* const* fine_tiles,
             ThreadPool& pool);

float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);

}  // namespace dmsi
