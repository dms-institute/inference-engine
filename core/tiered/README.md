# core/tiered/: four-tier memory

The memory system under every backend. Model data lives on the cheapest tier that can hold it and moves
toward the GPU only when it's about to be used:

```
Tier 3  HDD        cold store: every model, layer and table; big and cheap
          │  elevator (C-SCAN) scheduler, gap-tolerant read coalescing into 1–4 MB sequential reads
          ▼  parallel decompression (zstd / deflate)
Tier 2  NVMe/SSD   bounded warm cache: fixed-size slots, O(1) LRU, hard byte cap
          │  async promotion HDD → SSD
          ▼
Tier 1  RAM        pinned host block pool (PagedAttention-style allocator)
          │  DMA ring, RAM → VRAM
          ▼
Tier 0  VRAM       what's being computed on right now
```

This is DMSI's **Velocity** streaming design, originally built for open-world asset streaming on machines
where the HDD is the main store and SSD space is tight. It was already modelled partly on LLM paged-memory
offloading, so it maps directly onto inference:

| Inference data | Where it usually lives | Moves up when |
|---|---|---|
| Model library (many models, all quantizations) | HDD | a model is selected |
| Recently used models and layers | SSD | a request arrives |
| Layers for the next few steps; KV-cache pages | RAM | the layer is a few steps ahead |
| Current layers, active KV blocks, flow-field operators | VRAM | about to be computed |

Inference access patterns are far more predictable than a game camera (layer *n+1* always follows layer *n*),
so prefetching can be exact instead of guessed.

## Status

The code is ported as-is from Velocity and builds on its own:

```bash
cmake -S core/tiered -B build/tiered -DCMAKE_BUILD_TYPE=Release
cmake --build build/tiered -j
ctest --test-dir build/tiered --output-on-failure
```

Needs `libzstd`, `libdeflate` and `zlib`. The four tests pass: block allocator, decompressor, HDD sweep
fairness, and full HDD → SSD → RAM → VRAM streaming.

**Not done yet:**
- **The VRAM tier is simulated** (a host-memory pool). It needs a real GPU backend: CUDA, Vulkan or ROCm.
- **Tile size is 64 KB,** a texture-streaming default. Weight and KV blocks probably want larger tiles; benchmark it.
- **Prefetch is reactive.** Add a schedule-driven prefetcher that loads layer *n+k* while layer *n* runs.
- **No backend uses it yet.** First integration: stream GGUF tensors for the LLM backend, then flow-field operator
  tables for Geometric Cognition.
