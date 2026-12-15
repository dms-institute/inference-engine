# DMSI Inference Engine

A fast local inference engine for DMSI's AIs and for open models: make them run quickly and cheaply
on hardware people actually own.

The engine doesn't belong to any one model. A shared core (scheduling, memory, serving, benchmarks)
sits under one backend per model family, so a new AI plugs in as a new backend.

## Core idea: four-tier memory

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

## Backends

| Backend | Models | Status |
|---|---|---|
| [`backends/llm/`](backends/llm/) | Transformer LLMs in GGUF via llama.cpp. First target: femto-mini-1.0 26B (ternary) | Installer exists, untested on hardware |
| [`backends/geometric-cognition/`](backends/geometric-cognition/) | DMSI's [Geometric Cognition](https://github.com/dms-institute/geometric-cognition) AI (non-LLM) | Prototype runs on CPU; needs fast kernels |
| *(your model here)* | Any other AI: add a folder under `backends/` that implements the core interface | |

### LLM backend
Local LLM serving used across DMSI: AI Coder's `local-llm` provider and the DMSI OS `local-ai` step.

- Current target: **femto-mini-1.0 26B** (ternary, GGUF) on the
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
core/       shared engine: tiered/ (HDD→SSD→RAM→VRAM memory), backend interface, scheduling, serving
backends/   one folder per model family (llm/, geometric-cognition/, ...)
bench/      benchmark harness and recorded results, for every backend
docs/       design notes
```

## Benchmarks

Reproducible numbers, or it didn't happen. Record the hardware, model and commit, settings, speed
(tokens/s or tasks/s), memory, and an accuracy check (perplexity or an eval for LLMs, exact match for ARC).

## First tasks

1. Run the `local-ai` install from `dmsi-os` on a real machine, fix it, and record a baseline in `bench/`.
2. Write the benchmark script for the LLM backend: prompt-processing and generation tokens/s, plus peak RAM.
3. Give `core/tiered/` a real VRAM tier (CUDA or Vulkan) and a layer-ahead prefetcher.
4. Stream a GGUF model through the tiers, and measure tokens/s for a model larger than VRAM against the baseline.
5. Sketch the `core/` backend interface from the two backends' needs, then profile the Geometric Cognition ARC runner.

## Working rules

- Canonical home: `https://git.dmsinstitute.org/DMSI/inference-engine`, mirrored two ways with
  `https://github.com/dms-institute/inference-engine`. Push to either. Changes to `main` from GitHub must pass DMSI CI before they sync.
- Work on branches and open pull requests to `main`. Don't rewrite history on shared branches: the mirror stops on diverged history.
- Never commit model weights, API keys, `.env` files or personal paths. Download weights by URL and SHA-256 instead. This repo is public.

## License

Apache License 2.0. See [LICENSE](LICENSE).
