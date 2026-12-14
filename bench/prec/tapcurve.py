#!/usr/bin/env python3
"""PP-17: per-layer error curve between two ref-forward tap dumps (mean residual stream per layer and position):
relative L2 per (layer, position); prints per layer the median and p90 over positions >= --from (default 4: past the
sink), the value at position 0, and the median's growth over the previous layer.
usage: tapcurve.py <ref dump dir> <dump dir> [--from P]"""
import sys
import numpy as np
def read(d):
    b = np.fromfile(d + "/taps.bin", dtype="<i4")
    assert b[0] == 0x50415453
    D, L = int(b[2]), int(b[3])
    h = 4 + L
    rec = 2 + L * D
    n = (len(b) - h) // rec
    r = b[h:h + n * rec].reshape(n, rec)
    pos = r[:, 0].copy()
    x = r[:, 2:].view("<f4").reshape(n, L, D)
    return pos, x, [int(v) for v in b[4:4 + L]]
a, b = sys.argv[1], sys.argv[2]
frm = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 4
pa, xa, la = read(a)
pb, xb, lb = read(b)
assert la == lb and (pa == pb).all()
rel = np.linalg.norm(xa.astype(np.float64) - xb, axis=2) / np.maximum(np.linalg.norm(xa.astype(np.float64), axis=2), 1e-30)
sel = pa >= frm
prev = None
print(f"{'layer':>5} {'median':>10} {'p90':>10} {'pos0':>10} {'x prev':>7}")
for i, l in enumerate(la):
    m = np.median(rel[sel, i])
    print(f"{l:5d} {m:10.3e} {np.percentile(rel[sel, i], 90):10.3e} {rel[pa == 0, i][0] if (pa == 0).any() else float('nan'):10.3e} {m / prev if prev else float('nan'):7.2f}")
    prev = m
