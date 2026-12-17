# DMSI Inference Engine

A fast local inference engine for DMSI's AIs and for open models: make them run quickly and cheaply
on hardware people actually own.

New contributors: see [START_HERE.md](START_HERE.md).

The engine doesn't belong to any one model. A shared core (scheduling, memory, serving, benchmarks)
sits under one backend per model family, so a new AI plugs in as a new backend.

## Core idea 1: four-tier memory

Models don't have to fit in VRAM, or even in RAM. Every backend's data lives in a four-tier hierarchy
and streams toward the GPU just before it's needed:

```
HDD  ──►  NVMe/SSD  ──►  RAM  ──►  VRAM
cold      warm cache     pinned    computing
store     (bounded)      blocks    now
```

- **HDD** holds the whole model library cheaply. Reads are sorted and coalesced into long sequential runs, because HDDs are slow at random reads.
- **SSD** is a bounded warm cache with a hard byte cap, so it never fills a small drive.
- **RAM** is a pinned block pool with paged allocation, like PagedAttention, for layers that are coming up next and for KV-cache pages.
- **VRAM** holds only what's being computed right now.

The aim is to run models much larger than a machine's VRAM on ordinary hardware, at the best speed that hardware allows.
This comes from DMSI's Velocity streaming engine. The working code is in [`core/tiered/`](core/tiered/), with build steps and status there.

## Core idea 2: residual self-speculation

Every weight is split into coarse bits, kept in fast memory, and fine bits, which can live in slower memory. The coarse model drafts a few
tokens. One pass that adds the fine bits then checks them all, so the output is **identical** to the full model, but the fine
bits are read once per check instead of once per token. See [`core/residual/`](core/residual/).

**Status (2026-12-15):** a working CPU engine for Llama/Qwen2-family models ([`backends/llm/`](backends/llm/)).
On a laptop CPU, with Qwen2.5-3B under a memory cap smaller than the 4-bit model, it generated **9–12× faster than llama.cpp**
with output token-for-token identical to the 4-bit model. When the model fits in RAM, llama.cpp is still about 1.3–1.4× faster.
Full numbers and caveats: [`bench/2026-12-15-i7-1255U-qwen2.5-cpu.md`](bench/2026-12-15-i7-1255U-qwen2.5-cpu.md).

## Backends

| Backend | Models | Status |
|---|---|---|
| [`backends/llm/`](backends/llm/) | DMSI's own engine for Llama / Qwen2-family LLMs (safetensors → `.dmsi`), with RSS | Runs on CPU (AVX2/VNNI); benchmarked against llama.cpp |
| [`backends/geometric-cognition/`](backends/geometric-cognition/) | DMSI's [Geometric Cognition](https://github.com/dms-institute/geometric-cognition) AI (non-LLM) | Prototype runs on CPU; needs fast kernels |
| *(your model here)* | Any other AI: add a folder under `backends/` that implements the core interface | |

### LLM backend
DMSI's own C++ engine (converter, tokenizer, kernels, KV cache, self-speculative decoder). See [`backends/llm/`](backends/llm/).

Local LLM serving across DMSI (AI Coder's `local-llm` provider and the DMSI OS `local-ai` step) still uses llama.cpp today:

- Current serving target: **femto-mini-1.0 26B** (ternary, GGUF) on the
  [femtosense/llama.cpp](https://github.com/femtosense/llama.cpp) fork (PTQ1_0 + Hadamard + q3_0 KV cache).
- The installer is in `DMSI/dmsi-os` → `scripts/dmsi-install-apps.sh local-ai` (port 8080, 64K ctx).
  **It has only had a syntax check so far.**
- Work: throughput and latency on CPU-only and consumer-GPU machines, KV-cache and context tradeoffs,
  and an OpenAI-compatible endpoint DMSI tools can rely on.

### Geometric Cognition backend
Inference here is propagation through a resolvent flow field, roughly
`K_res(z) = (I − αA(z))⁻¹ − I − αA(z)`, plus Poincaré-disk-guided search over composed operators.
The ARC-AGI-2 prototype runs 1,000 tasks on CPU in seconds at depth 1, but cost explodes in
2–3 step composition search. Model code: [`geometric-cognition`](https://github.com/dms-institute/geometric-cognition) (`src/`).

- Work: fast and approximate resolvent solves (iterative, Krylov, low-rank, batched, GPU),
  and pruning and scheduling for the multi-step search.

## Layout

```
core/         shared engine: tiered/ (HDD→SSD→RAM→VRAM memory), residual/ (coarse+fine weights, fast kernels), backend interface, scheduling, serving
backends/     one folder per model family (llm/, geometric-cognition/, ...)
bench/        benchmark harness and recorded results, for every backend
experiments/  reproducible validation experiments (entropy, quality, draft acceptance, selective streaming)
docs/         design notes
```

## Benchmarks

Reproducible numbers, or it didn't happen. Record the hardware, model and commit, settings, speed
(tokens/s or tasks/s), memory, and an accuracy check (perplexity or an eval for LLMs, exact match for ARC).

## Next tasks

1. **GPU backend** (Vulkan first, so it runs on Intel/AMD/NVIDIA): coarse bits in VRAM, fine bits streamed over PCIe.
2. **Faster batched kernels** for prompt processing and verification. llama.cpp is 2.4× faster on pp512 today.
3. **Fair memory-matched comparison:** DMSI rss vs llama.cpp Q3_K_M at equal resident memory, on speed *and* quality.
4. **Bigger models on real hardware:** 7B–32B on machines where the 4-bit model doesn't fit, plus an 8-bit verifier (`--bits 8 --coarse 4`).
5. Speculative sampling (non-greedy RSS), RoPE scaling (Llama-3.1, YaRN), an OpenAI-compatible server, and a `femto-mini` path.
6. Profile the Geometric Cognition ARC runner and sketch the shared `core/` backend interface.

## Working rules

- Canonical home: `https://git.dmsinstitute.org/DMSI/inference-engine`, mirrored two ways with
  `https://github.com/dms-institute/inference-engine`. Push to either. Changes to `main` from GitHub must pass DMSI CI before they sync.
- Work on branches and open pull requests to `main`. Don't rewrite history on shared branches: the mirror stops on diverged history.
- Never commit model weights, API keys, `.env` files or personal paths. Download weights by URL and SHA-256 instead. This repo is public.

## License

Apache License 2.0. See [LICENSE](LICENSE).
