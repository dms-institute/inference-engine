# experiments/residual_self_spec/

Python (PyTorch, fake quantization) experiments behind the residual self-speculation design. The production
engine is in C++ ([`backends/llm/`](../../backends/llm/)). These experiments are where the ideas were checked first.

| Script | Question | Result (Qwen2.5-0.5B) |
|---|---|---|
| `run_compress.py` | Can the residual bits be compressed? | No: the fine bits are at ~1.00 bit/bit, both as entropy and with zstd. bf16 → ~10.6 bits ideal. |
| `run_quality.py --split nested:4:3` | Is the coarse model a good draft? Is the output exact? | 80% draft acceptance, 4.4 tokens per pass at k=16, output identical to the full model |
| `run_quality.py --split nested:4:2` | Is 2-bit coarse enough? | Not at 0.5B: draft perplexity in the thousands, 16% acceptance |
| selective residual (inside `run_quality.py`) | Can we stream only the important residual groups? | It's lossy: at 50% of the residual, output matched the full model on ~90% of tokens |

```
pip install torch transformers safetensors zstandard pyarrow numpy
mkdir data && curl -L -o data/wt2-test.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet
curl -L -o data/wt2-train.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet
python run_compress.py <hf-model-dir>
python run_quality.py <hf-model-dir> --split nested:4:3
```

`results/` holds the JSON from the runs above. In `quality-nested-4-3-rot64.json`, the selective rows' acceptance columns were
removed because of a bug in that run, now fixed. Their perplexity and agreement numbers are valid.
