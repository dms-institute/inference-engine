# Start here: DMSI Inference Engine

A fast local inference engine for DMSI's AIs and for open models. A shared core (four-tier HDD to SSD to RAM to VRAM memory, residual self-speculation, scheduling, serving, benchmarks) sits under one backend per model family. Today the LLM backend runs Llama / Qwen2-family models on CPU, and a Geometric Cognition backend is a prototype.

## Setup

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
build/backends/llm/dmsi-convert ~/hf/Qwen2.5-0.5B models/qwen05.dmsi --bits 4 --coarse 3
build/backends/llm/dmsi-run -m models/qwen05.dmsi -p "The capital of France is" -n 64
build/backends/llm/dmsi-run -m models/qwen05.dmsi --check -p "..."    # RSS output == full output?
build/backends/llm/dmsi-run -m models/qwen05.dmsi --bench
```

## Read in

- [README.md](README.md): the two core ideas and status.
- [backends/llm/README.md](backends/llm/README.md): build, convert, run and RSS modes.
- `core/tiered/` and `core/residual/`: the memory hierarchy and coarse/fine weight split.
- [bench/](bench/): harness and recorded results, including the CPU comparison against llama.cpp.
- [docs/README.md](docs/README.md) and `experiments/`.

## Good first tasks

1. Run `--bench` on your hardware and add a results file under `bench/` (CPU model, RAM, model, command, numbers).
2. Close the in-RAM gap: llama.cpp is still about 1.3–1.4x faster when the model fits in RAM. Profile and speed up a kernel in `core/residual/`.
3. Add a GPU path for one LLM kernel.
4. Geometric Cognition backend: fast or approximate resolvent solves (iterative, Krylov, low-rank, batched).
5. Add support for another open model family under `backends/`.

## How to contribute

1. Create a branch from `main` (for example `fix/short-description`).
2. Keep each change small and focused on one thing.
3. Run the checks listed above before you push.
4. Open a pull request against `main` on [DMSI Git](https://git.dmsinstitute.org/DMSI) and describe what changed and how you checked it.
5. Every speed claim needs a benchmark file in `bench/`, and every decoding change must pass `--check` (output identical to the full model) and `ctest`.

## Who to ask

David (DMSI). Open an issue on DMSI Git for questions, or mention it in your pull request.
