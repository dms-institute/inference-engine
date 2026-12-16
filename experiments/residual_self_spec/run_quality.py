"""Quality, draft acceptance and selective residual streaming, measured on a real model.

  1. Perplexity (wikitext-2 test): bf16 original, full (coarse + residual), coarse alone.
  2. Draft acceptance: the full model generates greedily; we count how often the coarse model
     predicts the same next token, then compute exactly how many verification passes greedy
     speculative decoding needs for draft lengths k. (For greedy decoding this is exact:
     inside an accepted run the draft's context equals the target's.)
  3. Selective residual: stream the residual only for the most important input groups,
     chosen statically (calibration) or per token (from the activations). Reports the quality and
     acceptance trade-off against the fraction of residual bytes moved.
  4. A real self-speculative decoding loop on a few prompts, checking that its output is
     token-for-token identical to the full model's greedy output.

Usage: python run_quality.py MODEL_DIR --split nested:4:2 [--rotate 64]
"""
import argparse
import json
import math
import os
import time

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rss

torch.set_grad_enabled(False)


def load_text(path):
    return "\n".join(pq.read_table(path).column("text").to_pylist())


def ppl(model, ids, windows, L=512):
    nll, n = 0.0, 0
    for w in range(windows):
        x = ids[w * L:(w + 1) * L][None]
        logits = model(x).logits[0, :-1]
        nll += torch.nn.functional.cross_entropy(logits.float(), x[0, 1:], reduction="sum").item()
        n += L - 1
    return math.exp(nll / n)


def passes_needed(match: list[bool], k: int) -> int:
    """Verification passes for greedy speculative decoding with draft length k.
    match[t]: the draft's prediction for token t equals the target's."""
    t, passes, T = 0, 0, len(match)
    while t < T:
        run = 0
        while run < k and t + run < T and match[t + run]:
            run += 1
        t += run + 1  # accepted run + one token from the verifier (correction or bonus)
        passes += 1
    return passes


def acceptance(model, prompts, gen_len, ks):
    rss.RSSLinear.mode = "full"
    seqs = [model.generate(p[None], max_new_tokens=gen_len, do_sample=False, min_new_tokens=gen_len)[0] for p in prompts]
    return acceptance_for(model, prompts, seqs, ks), seqs


def acceptance_for(model, prompts, seqs, ks):
    rss.RSSLinear.mode = "coarse"
    matches = []
    for p, s in zip(prompts, seqs):
        P = p.shape[0]
        pred = model(s[None]).logits[0, P - 1:-1].argmax(-1)
        matches.append((pred == s[P:]).tolist())
    rss.RSSLinear.mode = "full"
    flat = [m for ms in matches for m in ms]
    out = {"alpha": sum(flat) / len(flat)}
    for k in ks:
        total = sum(len(m) for m in matches)
        out[f"tokens_per_pass_k{k}"] = total / sum(passes_needed(m, k) for m in matches)
    return out


def acceptance_vs_verifier(model, prompts, seqs, ks):
    """Draft acceptance against the *current* verifier (e.g. a selective one), teacher-forced on seqs."""
    matches = []
    for p, s in zip(prompts, seqs):
        P = p.shape[0]
        rss.RSSLinear.mode = "coarse"
        d = model(s[None]).logits[0, P - 1:-1].argmax(-1)
        rss.RSSLinear.mode = "full"
        v = model(s[None]).logits[0, P - 1:-1].argmax(-1)
        matches.append((d == v).tolist())
    flat = [m for ms in matches for m in ms]
    out = {"alpha": sum(flat) / len(flat)}
    for k in ks:
        out[f"tokens_per_pass_k{k}"] = sum(len(m) for m in matches) / sum(passes_needed(m, k) for m in matches)
    return out


def target_matches(model, prompts, seqs):
    """Fraction of tokens where the current verifier agrees with the reference full-model output."""
    agree, n = 0, 0
    for p, s in zip(prompts, seqs):
        P = p.shape[0]
        pred = model(s[None]).logits[0, P - 1:-1].argmax(-1)
        agree += (pred == s[P:]).sum().item()
        n += s.shape[0] - P
    return agree / n


def self_spec_generate(model, prompt, n_new, k):
    """Real draft-then-verify loop (no KV cache, for clarity). Returns tokens and pass count."""
    seq, passes = prompt.clone(), 0
    while seq.shape[0] - prompt.shape[0] < n_new:
        rss.RSSLinear.mode = "coarse"
        draft = seq
        for _ in range(k):
            nxt = model(draft[None]).logits[0, -1].argmax()
            draft = torch.cat([draft, nxt[None]])
        rss.RSSLinear.mode = "full"
        logits = model(draft[None]).logits[0, seq.shape[0] - 1:]
        tgt = logits.argmax(-1)  # verifier's choice at each draft position, plus one bonus
        passes += 1
        prop = draft[seq.shape[0]:]
        acc = 0
        while acc < k and prop[acc] == tgt[acc]:
            acc += 1
        seq = torch.cat([seq, prop[:acc], tgt[acc:acc + 1]])
    rss.RSSLinear.mode = "full"
    return seq[: prompt.shape[0] + n_new], passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--split", default="nested:4:2", help="nested:TOTAL:COARSE or residual:COARSE:FINE")
    ap.add_argument("--rotate", type=int, default=64, help="Hadamard block size, 0 = off")
    ap.add_argument("--ppl-windows", type=int, default=40)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--fracs", default="0.5,0.25,0.125")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).eval()
    test = tok(load_text("data/wt2-test.parquet"), return_tensors="pt").input_ids[0]
    train = tok(load_text("data/wt2-train.parquet")[:400_000], return_tensors="pt").input_ids[0]
    # prompts: 128-token chunks spread through the test set (outside the ppl windows)
    base = a.ppl_windows * 512
    prompts = [test[base + i * 1000: base + i * 1000 + 128] for i in range(a.prompts)]
    ks = [2, 4, 8, 16]
    R = {"model": os.path.basename(a.model_dir.rstrip("/")), "split": a.split, "rotate": a.rotate}

    R["ppl_bf16"] = ppl(model, test, a.ppl_windows)
    print("ppl original", R["ppl_bf16"], flush=True)

    kind, x, y = a.split.split(":")
    x, y = int(x), int(y)
    fn = (lambda w: rss.split_nested(w, x, y)) if kind == "nested" else (lambda w: rss.split_residual(w, x, y))
    layers = rss.patch_model(model, fn, a.rotate or None)
    print(f"patched {len(layers)} linears in {time.time()-t0:.0f}s", flush=True)

    rss.RSSLinear.mode = "full"
    R["ppl_full"] = ppl(model, test, a.ppl_windows)
    rss.RSSLinear.mode = "coarse"
    R["ppl_coarse"] = ppl(model, test, a.ppl_windows)
    rss.RSSLinear.mode = "full"
    print("ppl full", R["ppl_full"], "coarse", R["ppl_coarse"], flush=True)

    R["accept_full"], ref = acceptance(model, prompts, a.gen, ks)
    print("acceptance", R["accept_full"], flush=True)

    # exactness check of the real loop
    exact = []
    for p, s in zip(prompts[:3], ref[:3]):
        out, passes = self_spec_generate(model, p, 32, 4)
        exact.append(bool(torch.equal(out, s[: p.shape[0] + 32])))
    R["self_spec_identical_to_full_greedy"] = exact
    print("self-spec identical:", exact, flush=True)

    # calibration for static selection
    for l in layers:
        l.calibrating = True
    for w in range(8):
        model(train[w * 512:(w + 1) * 512][None])
    for l in layers:
        l.calibrating = False

    R["selective"] = []
    for mode in ("static", "dynamic"):
        for f in [float(v) for v in a.fracs.split(",")]:
            (rss.set_static_selection if mode == "static" else rss.set_dynamic_selection)(layers, f)
            row = {"mode": mode, "residual_fraction": f, "ppl": ppl(model, test, a.ppl_windows)}
            row.update(acceptance_vs_verifier(model, prompts, ref, ks))
            row["agrees_with_full"] = target_matches(model, prompts, ref)
            R["selective"].append(row)
            print(row, flush=True)
    rss.set_static_selection(layers, None)
    R["seconds"] = time.time() - t0
    out = a.out or f"results/quality-{a.split.replace(':','-')}-rot{a.rotate}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
