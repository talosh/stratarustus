#!/usr/bin/env python3
"""Next-token NLL of teacher-forced / score-tail logit dumps against the fixture's own tokens (row p predicts token
p + 1), FP64 log-softmax; paired block bootstrap (blocks of 32 positions, resampled within each fixture) of each arm
minus the first arm, pooled over fixtures.
usage: nll.py <root> <fixtures dir> <fixture,...> <arm> <arm>...   (dumps in <root>/<fixture>/<arm>/logits.bin)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "oracle"))
from kl import read_logits, logsm
root, fxd, fxs, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4:]
per = {a: [] for a in arms}
for f in fxs:
    tok = [int(t) for t in open(f"{fxd}/{f}.tokens").read().strip().split(",")]
    rows = {a: read_logits(f"{root}/{f}/{a}/logits.bin") for a in arms}
    ps = sorted(set.intersection(*(set(r) for r in rows.values())))
    ps = [p for p in ps if p + 1 < len(tok)]
    for a in arms:
        per[a].append(np.array([-logsm(rows[a][p])[tok[p + 1]] for p in ps]))
    print(f"{f}: {len(ps)} positions; " + "  ".join(f"{a} {per[a][-1].mean():.4f}" for a in arms))
rng = np.random.default_rng(7)
base = arms[0]
for a in arms[1:]:
    d = [x - y for x, y in zip(per[a], per[base])]
    tot = np.concatenate(d).mean()
    bs = []
    for _ in range(2000):
        s = []
        for v in d:
            nb = max(1, len(v) // 32)
            idx = rng.integers(0, nb, nb)
            s.append(np.concatenate([v[i * 32:(i + 1) * 32] for i in idx]))
        bs.append(np.concatenate(s).mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"pooled NLL {a} - {base}: {tot:+.5f} nats/token (95% CI {lo:+.5f} .. {hi:+.5f}); {a} {np.concatenate(per[a]).mean():.5f} vs {np.concatenate(per[base]).mean():.5f}")
