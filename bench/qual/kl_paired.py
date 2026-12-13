#!/usr/bin/env python3
"""Paired KL test of one switch: per position KL(ref || b) - KL(ref || a), block bootstrap (blocks of 32 consecutive
positions, resampled within each fixture), pooled over fixtures.

usage: kl_paired.py <root> <ref> <a> <b> <fixture>...     (dumps in <root>/<fixture>/<arm>/logits.bin)
Prints per fixture means and the pooled relative change of the mean KL with its 95% interval."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
from kl import logsm, read_logits

root, ref, a, b = sys.argv[1:5]
A, B = [], []
for f in sys.argv[5:]:
    r, x, y = (read_logits(f"{root}/{f}/{k}/logits.bin") for k in (ref, a, b))
    ps = sorted(set(r) & set(x) & set(y))
    ka, kb, t = [], [], [0, 0]
    for p in ps:
        lr = logsm(r[p]); pr = np.exp(lr)
        la, lb = logsm(x[p]), logsm(y[p])
        ka.append(float((pr * (lr - la)).sum())); kb.append(float((pr * (lr - lb)).sum()))
        t[0] += lr.argmax() == la.argmax(); t[1] += lr.argmax() == lb.argmax()
    ka, kb = np.array(ka), np.array(kb)
    A.append(ka); B.append(kb)
    print(f"{f:10s} n={len(ps)}  {a} KL {ka.mean():.3e} top-1 {100*t[0]/len(ps):.2f}%   {b} KL {kb.mean():.3e} top-1 {100*t[1]/len(ps):.2f}%   b worse at {100*(kb > ka).mean():.1f}% of positions")
rng = np.random.default_rng(1)
rel = []
for _ in range(10000):
    sa = sb = 0.0
    for ka, kb in zip(A, B):
        n = len(ka) // 32
        i = rng.integers(0, n, n)
        sa += ka[: n * 32].reshape(n, 32).sum(1)[i].sum(); sb += kb[: n * 32].reshape(n, 32).sum(1)[i].sum()
    rel.append(sb / sa - 1)
ma, mb = np.concatenate(A).mean(), np.concatenate(B).mean()
lo, hi = np.percentile(rel, [2.5, 97.5])
print(f"pooled n={sum(map(len, A))}: {ma:.3e} -> {mb:.3e} ({100*(mb/ma-1):+.1f}%), 95% interval {100*lo:+.1f}% .. {100*hi:+.1f}%")
