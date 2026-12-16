"""How compressible are LLM weights, really? Measured on real weights.

Reports bits per weight for:
  bf16 raw          : sign / exponent / mantissa entropy and zstd
  coarse codes      : order-0 entropy, i.e. what an ideal entropy coder (rANS) would need
  fine (residual)   : order-0 entropy, entropy conditioned on the coarse code, and zstd

Usage: python run_compress.py MODEL_DIR [--layers 0,6,12,18,23]
"""
import argparse
import glob
import json
import math
import os

import torch
import zstandard
from safetensors import safe_open

import rss


def entropy(codes: torch.Tensor, n: int) -> float:
    p = torch.bincount(codes.flatten().long(), minlength=n).double()
    p = p[p > 0] / p.sum()
    return float(-(p * p.log2()).sum())


def cond_entropy(fine: torch.Tensor, coarse: torch.Tensor, nf: int, nc: int) -> float:
    joint = coarse.flatten().long() * nf + fine.flatten().long()
    return entropy(joint, nf * nc) - entropy(coarse, nc)


def pack(codes: torch.Tensor, bits: int) -> bytes:
    c = codes.flatten().to(torch.uint8)
    if bits in (1, 2, 4):
        per = 8 // bits
        c = c[: c.numel() // per * per].reshape(-1, per).int()
        out = torch.zeros(c.shape[0], dtype=torch.int32)
        for k in range(per):
            out |= c[:, k] << (k * bits)
        return out.to(torch.uint8).numpy().tobytes()
    return c.numpy().tobytes()


def zstd_bits(data: bytes, nweights: int) -> float:
    return len(zstandard.ZstdCompressor(level=19).compress(data)) * 8 / nweights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--layers", default="0,6,12,18,23")
    ap.add_argument("--out", default="results/compress.json")
    a = ap.parse_args()
    layers = {int(x) for x in a.layers.split(",")}
    files = glob.glob(os.path.join(a.model_dir, "*.safetensors"))

    weights = []
    for f in files:
        with safe_open(f, "pt") as st:
            for k in st.keys():
                parts = k.split(".")
                if "layers" in parts and k.endswith("proj.weight") and int(parts[parts.index("layers") + 1]) in layers:
                    weights.append((k, st.get_tensor(k)))
    n = sum(w.numel() for _, w in weights)
    print(f"{len(weights)} matrices, {n/1e6:.1f}M weights")

    res = {"weights": n}
    # ---- raw bf16
    raw = torch.cat([w.flatten().to(torch.bfloat16) for _, w in weights]).view(torch.int16).int() & 0xFFFF
    sign, expo, mant = raw >> 15, (raw >> 7) & 0xFF, raw & 0x7F
    res["bf16"] = {
        "sign": entropy(sign, 2), "exponent": entropy(expo, 256), "mantissa": entropy(mant, 128),
        "ideal_bits": entropy(sign, 2) + entropy(expo, 256) + entropy(mant, 128),
        "zstd_bits": zstd_bits(raw.to(torch.int16).numpy().tobytes(), n),
    }
    print("bf16", json.dumps({k: round(v, 3) for k, v in res["bf16"].items()}))

    configs = [
        ("nested 4 = 2+2", lambda w: rss.split_nested(w, 4, 2)),
        ("nested 4 = 3+1", lambda w: rss.split_nested(w, 4, 3)),
        ("nested 8 = 3+5", lambda w: rss.split_nested(w, 8, 3)),
        ("residual 2+2", lambda w: rss.split_residual(w, 2, 2)),
    ]
    for rot in (None, 64):
        for name, fn in configs:
            hc = hf = hfc = zf = zc = 0.0
            for _, w in weights:
                w = w.float()
                if rot:
                    w = rss.rotate_in(w, rss.hadamard(rot))
                s = fn(w)
                nc, nf = 1 << s.coarse_bits, 1 << s.fine_bits
                frac = w.numel() / n
                hc += frac * entropy(s.coarse_codes, nc)
                hf += frac * entropy(s.fine_codes, nf)
                hfc += frac * cond_entropy(s.fine_codes, s.coarse_codes, nf, nc)
                zc += zstd_bits(pack(s.coarse_codes, s.coarse_bits), n)
                zf += zstd_bits(pack(s.fine_codes, s.fine_bits), n)
            key = f"{name} | {'hadamard' if rot else 'no rotation'}"
            res[key] = dict(coarse_bits=s.coarse_bits, coarse_entropy=hc, coarse_zstd=zc,
                            fine_bits=s.fine_bits, fine_entropy=hf, fine_entropy_given_coarse=hfc, fine_zstd=zf)
            print(key, json.dumps({k: round(v, 3) for k, v in res[key].items()}))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
