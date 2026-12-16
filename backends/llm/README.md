# backends/llm/: the DMSI LLM engine

A standalone C++ inference engine for Llama- and Qwen2-family transformer LLMs. Nothing from
llama.cpp is used: it has its own converter, tokenizer, kernels, KV cache and decoder.

What makes it different is **residual self-speculation (RSS)**: every weight is split into
resident coarse bits and streamable fine bits. The coarse bits draft tokens, and one pass that
adds the fine bits verifies them all. Output is identical to the full-precision model, but the fine bits are
read once per verification pass instead of once per token. The design is in [`core/residual/`](../../core/residual/).

## Build

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # from the repo root
cmake --build build
ctest --test-dir build
```

Needs a C++20 compiler and libzstd, libdeflate, zlib (for the tiered core). It uses AVX2, plus AVX-VNNI when
present. Other CPUs fall back to scalar code.

## Use

```
# convert a Hugging Face model (safetensors + tokenizer.json): 4-bit = 3 coarse + 1 fine
build/backends/llm/dmsi-convert ~/hf/Qwen2.5-0.5B models/qwen05.dmsi --bits 4 --coarse 3

# generate
build/backends/llm/dmsi-run -m models/qwen05.dmsi -p "The capital of France is" -n 64

# modes: full (normal 4-bit), draft (coarse only), rss (self-speculative, k drafted tokens per pass)
build/backends/llm/dmsi-run -m models/qwen05.dmsi --mode rss -k 4 --fine stream -p "..."

# where the fine bits live: resident (RAM), stream (NVMe, O_DIRECT, layer prefetch),
# tiered (core/tiered: HDD -> SSD cache -> RAM, with --ram-mb, --ssd-cache, --ssd-mb)
build/backends/llm/dmsi-run -m models/qwen05.dmsi --mode rss --fine tiered --ram-mb 64 -p "..."

# checks and measurements
build/backends/llm/dmsi-run -m models/qwen05.dmsi --check -p "..."      # rss output == full output?
build/backends/llm/dmsi-run -m models/qwen05.dmsi --bench                # pp/tg tok/s for every mode
build/backends/llm/dmsi-run -m models/qwen05.dmsi --ppl wiki.test.raw    # perplexity (llama.cpp convention)
```

The converter writes two files: `model.dmsi` (config, tokenizer, norms, scales, coarse planes,
embedding/lm_head) and `model.dmsi.fine` (fine planes, in 64 KB tiles in a VPAK archive that the tiered core can serve).

## What's implemented

- Converter: safetensors (BF16/F16/F32, sharded), config.json, tokenizer.json. Block-64 Hadamard rotation,
  group-64 asymmetric quantization with an MSE-optimal range search, and bit-plane split into coarse and fine. Tied embeddings are shared with lm_head.
- Tokenizer: byte-level BPE with the Qwen2 / Llama-3 pre-tokenizer and added and special tokens.
  It matches Hugging Face token for token on all 298,939 tokens of WikiText-2 test and on a multilingual, emoji and code sample.
- Kernels (`core/residual/qmatrix`): bit planes are merged into one byte per weight, with int8 activations,
  AVX-VNNI `vpdpbusd` (or AVX2 `vpmaddubsw`), multithreaded over rows, and n tokens per weight read.
  Results are bit-identical regardless of batch size or where the fine bytes came from.
- Transformer: RMSNorm, RoPE (rotate-half), grouped-query attention, QKV bias, SwiGLU, fp32 KV cache.
- Decoding: greedy or temperature/top-p sampling. RSS is greedy and checked to be token-for-token identical to full mode.

## Limits (today)

- CPU only. A GPU backend (Vulkan or CUDA) is the next big piece, and it's where the coarse/fine split pays off most:
  coarse bits go in VRAM, fine bits stay in RAM or on SSD.
- RoPE scaling (Llama-3.1 `rope_type: llama3`, YaRN) isn't implemented, so it uses plain RoPE only.
- Unicode letter classes in the pre-tokenizer are approximated outside ASCII (exact on the tests above).
- Attention is a simple fp32 loop (no flash attention), so it gets slow for very long contexts.
- RSS needs greedy decoding. Speculative sampling (rejection sampling) isn't implemented.

Benchmarks and comparisons with llama.cpp: [`bench/`](../../bench/).
