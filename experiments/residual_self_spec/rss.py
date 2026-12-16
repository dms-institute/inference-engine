"""Residual self-speculation (RSS): reference implementation for experiments.

Every linear weight is split into
  coarse   : a low-bit code that stays resident in fast memory (VRAM, or RAM on an iGPU)
  residual : the extra bits that turn the coarse code back into a normal 4- or 8-bit model,
             kept in a slower tier and streamed in only for verification passes.

The coarse model drafts tokens; the full model (coarse + residual) verifies them. Under greedy
decoding the output is identical to running the full model alone.

The full matmul splits exactly:  W_full x = W_coarse x + R x,
so a verification pass reuses the resident coarse weights and only the residual bits cross the slow link.

This file simulates the arithmetic in PyTorch (fake quantization). Packed formats and
kernels live in core/residual/ (C++).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

GROUP = 64


# --------------------------------------------------------------------------------------
# Incoherence rotation: block Hadamard on the input dimension.
# W x = (W H)(H^T x); H is orthonormal, so the product is unchanged. W H has no outliers and is
# close to Gaussian, which makes low-bit quantization much better. Kernels apply H to x with a
# fast Walsh-Hadamard transform (n log n adds), so it costs almost nothing.
# --------------------------------------------------------------------------------------
def hadamard(n: int) -> torch.Tensor:
    assert n & (n - 1) == 0
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rotate_in(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal Hadamard (block = h.shape[0]) to the last dim."""
    b = h.shape[0]
    shp = x.shape
    return (x.reshape(*shp[:-1], shp[-1] // b, b) @ h).reshape(shp)


# --------------------------------------------------------------------------------------
# Group-wise asymmetric round-to-nearest with MSE-optimal range shrink.
# --------------------------------------------------------------------------------------
@dataclass
class QTensor:
    q: torch.Tensor      # uint8 codes, shape [out, in]
    scale: torch.Tensor  # [out, in/G]
    zero: torch.Tensor   # [out, in/G]  (dequant = zero + scale * q)
    bits: int

    def dequant(self) -> torch.Tensor:
        o, i = self.q.shape
        g = self.q.reshape(o, i // GROUP, GROUP).float()
        return (self.zero[..., None] + self.scale[..., None] * g).reshape(o, i)


def quant_rtn(w: torch.Tensor, bits: int, grid: int = 20, min_shrink: float = 0.6) -> QTensor:
    o, i = w.shape
    wg = w.reshape(o, i // GROUP, GROUP)
    lo, hi = wg.amin(-1), wg.amax(-1)
    levels = 2 ** bits - 1
    best_err = torch.full(lo.shape, float("inf"))
    best_s, best_z = None, None
    for t in torch.linspace(1.0, min_shrink, grid):
        mid = (lo + hi) / 2
        l, h = mid + (lo - mid) * t, mid + (hi - mid) * t
        s = ((h - l) / levels).clamp_min(1e-10)
        q = ((wg - l[..., None]) / s[..., None]).round().clamp(0, levels)
        err = ((l[..., None] + s[..., None] * q - wg) ** 2).sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = s if best_s is None else torch.where(better, s, best_s)
        best_z = l if best_z is None else torch.where(better, l, best_z)
    q = ((wg - best_z[..., None]) / best_s[..., None]).round().clamp(0, levels)
    return QTensor(q.reshape(o, i).to(torch.uint8), best_s, best_z, bits)


# --------------------------------------------------------------------------------------
# Two ways to split a weight into coarse + residual.
# --------------------------------------------------------------------------------------
@dataclass
class Split:
    coarse: torch.Tensor    # dequantized coarse weight (rotated basis)
    residual: torch.Tensor  # dequantized residual (rotated basis); coarse + residual = full
    coarse_codes: torch.Tensor
    fine_codes: torch.Tensor
    coarse_bits: int
    fine_bits: int


def split_nested(w: torch.Tensor, total_bits: int, coarse_bits: int) -> Split:
    """Quantize once at `total_bits`; coarse = top bits, fine = low bits (bit-plane split).
    The coarse value is the centre of its bin, so W_full - W_coarse = scale * (fine - (2^f - 1)/2).
    The residual needs only the fine bits plus the scale, which is already resident."""
    qt = quant_rtn(w, total_bits)
    f = total_bits - coarse_bits
    hi, lo = qt.q >> f, qt.q & ((1 << f) - 1)
    o, i = w.shape
    sc = qt.scale[..., None]
    full = qt.dequant()
    centre = (hi.float() * (1 << f) + ((1 << f) - 1) / 2).reshape(o, i // GROUP, GROUP)
    coarse = (qt.zero[..., None] + sc * centre).reshape(o, i)
    return Split(coarse, full - coarse, hi, lo, coarse_bits, f)


def split_residual(w: torch.Tensor, coarse_bits: int, fine_bits: int) -> Split:
    """Two-stage residual quantization: the best coarse_bits quantizer, then quantize the
    error with fine_bits per group. Each stage has its own scales (about 0.5 extra bits/weight)."""
    qc = quant_rtn(w, coarse_bits)
    coarse = qc.dequant()
    qf = quant_rtn(w - coarse, fine_bits)
    return Split(coarse, qf.dequant(), qc.q, qf.q, coarse_bits, fine_bits)


# --------------------------------------------------------------------------------------
# Drop-in linear layer with three modes.
# --------------------------------------------------------------------------------------
class RSSLinear(nn.Module):
    mode = "full"  # class-wide switch: "coarse" (draft), "full" (verify)

    def __init__(self, lin: nn.Linear, split_fn, rotate: int | None):
        super().__init__()
        w = lin.weight.detach().float()
        self.h = hadamard(rotate) if rotate else None
        if self.h is not None:
            w = rotate_in(w, self.h)
        s = split_fn(w)
        self.coarse = nn.Parameter(s.coarse, requires_grad=False)
        self.residual = nn.Parameter(s.residual, requires_grad=False)
        self.stats = dict(coarse_codes=s.coarse_codes, fine_codes=s.fine_codes,
                          coarse_bits=s.coarse_bits, fine_bits=s.fine_bits)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().float(), requires_grad=False)
        self.col_keep: torch.Tensor | None = None  # static selection over input groups
        self.dyn_keep_frac: float | None = None     # dynamic per-token selection
        self.act_sq = torch.zeros(w.shape[1])       # calibration: E[x^2] per input channel
        self.calibrating = False
        self.n_cal = 0

    def forward(self, x):
        if self.h is not None:
            x = rotate_in(x, self.h)
        if self.calibrating:
            self.act_sq += x.reshape(-1, x.shape[-1]).pow(2).sum(0)
            self.n_cal += x.reshape(-1, x.shape[-1]).shape[0]
        y = x @ self.coarse.T
        if RSSLinear.mode == "full":
            if self.col_keep is not None:
                xm = x * self.col_keep.repeat_interleave(GROUP)
                y = y + xm @ self.residual.T
            elif self.dyn_keep_frac is not None:
                g = x.reshape(*x.shape[:-1], -1, GROUP)
                score = g.pow(2).sum(-1) * self.res_col_norm  # per-token importance of each group
                k = max(1, round(self.dyn_keep_frac * score.shape[-1]))
                thr = score.topk(k, dim=-1).values[..., -1:]
                xm = (g * (score >= thr)[..., None]).reshape(x.shape)
                y = y + xm @ self.residual.T
            else:
                y = y + x @ self.residual.T
        if self.bias is not None:
            y = y + self.bias
        return y

    # importance of streaming input group j: E[x_j^2] * ||R[:, j]||^2  (expected output error)
    @property
    def res_col_norm(self):
        if not hasattr(self, "_rcn"):
            r = self.residual.reshape(self.residual.shape[0], -1, GROUP)
            self._rcn = r.pow(2).sum((0, 2))
        return self._rcn

    def static_importance(self):
        a = (self.act_sq / max(self.n_cal, 1)).reshape(-1, GROUP).sum(-1)
        return a * self.res_col_norm


def patch_model(model: nn.Module, split_fn, rotate: int | None = 64) -> list[RSSLinear]:
    """Replace every linear layer inside the transformer blocks (not embeddings / lm_head)."""
    layers = []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and ".layers." in f".{full}":
                new = RSSLinear(child, split_fn, rotate)
                setattr(mod, cname, new)
                layers.append(new)
    return layers


def set_static_selection(layers: list[RSSLinear], keep_frac: float | None):
    for l in layers:
        l.dyn_keep_frac = None
        if keep_frac is None:
            l.col_keep = None
            continue
        imp = l.static_importance()
        k = max(1, round(keep_frac * imp.numel()))
        keep = torch.zeros_like(imp)
        keep[imp.topk(k).indices] = 1
        l.col_keep = keep


def set_dynamic_selection(layers: list[RSSLinear], keep_frac: float | None):
    for l in layers:
        l.col_keep = None
        l.dyn_keep_frac = keep_frac
