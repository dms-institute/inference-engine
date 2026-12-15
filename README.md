# DMSI Inference Engine

The inference workstream of **DMSI AI**: making DMSI's models run fast, cheaply and
locally, on hardware people actually own.

DMSI AI has two halves:

| Half | What it is | Where it lives |
|---|---|---|
| **Models / research** | Geometric Cognition: DMSI's theory of cognition and the AI that implements it, plus the persona and tool overlay | [`geometric-cognition`](https://github.com/dms-institute/geometric-cognition); [`dms-institute-ai`](https://github.com/dms-institute/dms-institute-ai) for the DSH overlay |
| **Inference** (this repo) | Runtimes, kernels, quantization, serving and benchmarks | `inference-engine` |

## Scope

### 1. LLM inference (`llm/`)
Local LLM serving used across DMSI (AI Coder's `local-llm` provider and the DMSI OS `local-ai` step).

- Current target model: **femto-mini-1.0 26B** (ternary, GGUF), served by the
  [femtosense/llama.cpp](https://github.com/femtosense/llama.cpp) fork (PTQ1_0 + Hadamard + q3_0 KV cache).
- The install path is in `DMSI/dmsi-os` → `scripts/dmsi-install-apps.sh local-ai` (port 8080, 64K ctx).
  **It has only had a syntax check so far.** Getting it running end to end on real hardware is the first task.
- Then: throughput and latency on CPU-only and consumer-GPU machines, KV-cache and context tradeoffs,
  and an OpenAI-compatible endpoint that DMSI tools can rely on.

### 2. Geometric Cognition inference (`ffc/`)
DMSI's own (non-LLM) model. Inference is propagation through a resolvent flow field,
roughly `K_res(z) = (I − αA(z))⁻¹ − I − αA(z)`, plus Poincaré-disk-guided search over
composed operators. The current ARC-AGI-2 prototype runs all 1,000 tasks on CPU in seconds at depth 1,
but multi-step (2–3 step) composition search is where cost explodes.
The code lives in [`geometric-cognition`](https://github.com/dms-institute/geometric-cognition) (`src/poincare_rcd_arc2_v*.py`).

Inference work here:
- fast and approximate resolvent solves (iterative / Krylov / low-rank, batched, GPU);
- pruning and scheduling for the multi-step beam search;
- a stable `ffc` runtime interface so research code can change without breaking the runtime.

Research code stays in `geometric-cognition`; this repo gets the runtime and kernels, behind a defined interface.

### 3. Benchmarks (`bench/`)
Reproducible numbers, or it didn't happen: hardware, model/commit, settings, tokens/s or tasks/s,
memory, and accuracy (an exact-match check for ARC; a perplexity or eval check for LLMs).

## Layout

```
llm/     LLM runtime configs, build scripts, serving
ffc/     Geometric Cognition runtime and kernels (flow-field solves)
bench/   benchmark harness and recorded results
docs/    design notes
```

## First tasks

1. Run the `local-ai` install from `dmsi-os` on a real machine, then fix it and record a baseline in `bench/`.
2. Write a benchmark script for femto-mini covering prompt-processing and generation tokens/s, plus peak RAM.
3. Profile the FFC ARC-AGI-2 runner and find where time goes in multi-step search.

## Working rules

- Canonical home: `https://git.dmsinstitute.org/DMSI/inference-engine`, mirrored two ways with
  `https://github.com/dms-institute/inference-engine`. Push to either. Changes to `main` from GitHub must pass DMSI CI before they sync.
- Work on branches and open pull requests to `main`. Don't rewrite history on shared branches: the mirror stops on diverged history.
- Never commit model weights, API keys, `.env` files or personal paths. Download weights by URL and SHA-256 instead. This repo is public.

## License

Apache License 2.0. See [LICENSE](LICENSE).
