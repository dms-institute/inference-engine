# core/residual/: residual self-speculation (RSS)

Packed coarse+residual weight format and reference CPU kernels for running a full-precision model
without keeping all of its bits in fast memory.

## How it works

Every linear weight `W` (`rows × cols`) is rotated along its input dimension by a block-64
orthonormal Walsh–Hadamard transform (`W_rot = W H`, `x_rot = H^T x`), quantized at `total_bits`
per weight in groups of 64, and split along bit planes:

```
q (total_bits) = (coarse << fine_bits) | fine
```

- **Coarse plane** (`coarse_bits`, e.g. 2 or 3 bits) + per-group `scale`/`zero` stay **resident**
  in fast memory (VRAM, or RAM on an iGPU).
- **Fine plane** (`fine_bits = total_bits - coarse_bits`) lives in slower tiers (RAM / SSD / HDD)
  in ≤64 KB tiles indexed by `(input_group, row_block)`, flowing directly through `core/tiered/`.

Because coarse weights are dequantized at the centre of each bin (`c = (2^fine_bits - 1) / 2`),
the full matrix multiply splits **exactly**:

```
W_full x = W_coarse x + R x
R[r, i]  = scale[r, g] * (fine[r, i] - c)
```

1. **Draft** `k` tokens using only the resident coarse weights (`coarse_matmul`).
2. **Verify** all `k` tokens in one pass: reuse the resident coarse weights, stream each fine tile
   **once** for all `k` tokens (`apply_fine_tile`), and amortize the residual bandwidth by `k`
   (or by the expected accepted run length). Under greedy decoding, the output is token-for-token
   identical to the full-precision model.
3. **Selective residual** (optional, approximate): rank input groups by
   `||x_g||^2 * ||R[:, g]||^2` (`select_groups`) and stream only the highest-impact fine tiles.

Note: fine residual bits are near-maximum entropy (~1.00 bit/bit even under zstd), because neural
network weights behave like high-entropy noise at low bit planes. The win comes from **not
streaming them on draft steps, amortizing each stream over `k` verified tokens, and skipping
low-impact input groups**—not from lossless compression of the residual bits.

## Two implementations

- `residual.hpp` / `residual.cpp`: the **reference** format and scalar kernels (sequential bit packing). They show
  the math is exact, and the `core/tiered/` integration test uses them.
- `qmatrix.hpp` / `qmatrix.cpp`: the **fast** engine kernels used by [`backends/llm/`](../../backends/llm/):
  - SIMD-friendly bit planes (4/2/1-bit planes, LSB first), merged into one byte per weight in registers
  - int8 activations per group of 64, AVX-VNNI `vpdpbusd` (AVX2 `vpmaddubsw` fallback)
  - compile-time specialized per (coarse, fine) layout, multithreaded over rows, n tokens per weight read
  - fp16 scales and zeros, quantization with an fp16-aware MSE range search

  Full-mode results are bit-identical whatever the batch size and wherever the fine bytes came from
  (resident, streamed buffer, or a tier lease). That is what makes RSS output identical to normal decoding.

## Build and test

From the repo root:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
build/core/residual/qmatrix_bench 4096 4096     # fast kernels
build/core/residual/residual_bench 4096         # reference kernels
```

Tests cover bit-packing round trips (1–8 bits), FWHT orthonormality, exact coarse+fine equivalence
(`4=2+2`, `4=3+1`, `8=3+5`, `8=4+4`), bit-exact batched vs. single-token results, selective residual
recovery, and end-to-end streaming of 64 KB fine tiles through `core/tiered/` (`VpakWriter` →
HDD → SSD cache → RAM → kernel).

## Results

See [`bench/`](../../bench/). In short, for Qwen2.5-3B on a laptop CPU with a model that doesn't fit the memory cap,
RSS ran 9–12× faster than llama.cpp, with output token-for-token identical to the 4-bit model. When everything
fits in RAM, RSS doesn't help on a CPU, and llama.cpp is faster.

## Not done yet

- GPU kernels (Vulkan / CUDA). That's where RSS should pay off most: coarse bits in VRAM, fine bits over PCIe.
- Speculative *sampling* (RSS is greedy today).
- Selective residual inside the engine. The experiments show it's lossy (output matched the full model on only about 90% of tokens at 50% of the residual),
  so it stays an experiment.
