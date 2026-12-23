#!/usr/bin/env python3
"""PP-14: rank routed expert down projections for the weight mixture.

usage: pp14rank.py <down-delta.bin> <out dir> <calib files...>
score[l][e] = sum_i delta[l][e][i] * M[l][e][i] / T, with delta = ||(donor - base)[:, i]||^2 (expert-delta) and
M = sum over calibration tokens of w^2 a_i^2 (WM_CALIB_MOE, exact arithmetic): the expected squared change of the
layer's routed output per token, E||sum_j w_j (W8 - W6)_ej a_j||^2, under a diagonal activation model (cross-channel
and cross-expert terms dropped). Every expert costs the same bytes, so the ranking per byte is the ranking by score.
Writes sets for WM_DOWN_DONOR_SET: top<N>.set, rand<N>.set (seed 1414), layer<L>.set (best whole layer), all.set,
and rank.tsv / summary.txt.
"""
import os
import sys
import numpy as np


def read_delta(p):
    b = open(p, "rb").read()
    L, ne, ff = np.frombuffer(b, "<u4", 3)
    a = np.frombuffer(b, "<f8", offset=12).reshape(L, 2, ne, ff)
    return a[:, 0], a[:, 1]


def read_calib(p):
    b = open(p, "rb").read()
    L, ne, ff = (int(x) for x in np.frombuffer(b, "<u4", 3))
    m2 = np.frombuffer(b, "<f8", L * ne * ff, 12).reshape(L, ne, ff)
    sel = np.frombuffer(b, "<f8", L * ne * 3, 12 + 8 * L * ne * ff).reshape(L, ne, 3)
    return m2, sel


def main():
    dp, out, cals = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    delta, base = read_delta(dp)
    M = None
    S = None
    for c in cals:
        m2, sel = read_calib(c)
        M = m2.copy() if M is None else M + m2
        S = sel.copy() if S is None else S + sel
    L, ne, ff = delta.shape
    tokens = S[0, :, 0].sum() / 8  # selections per layer / k
    score = (delta * M).sum(axis=2) / tokens  # [L][ne]
    rel = (delta * M).sum(axis=2) / np.maximum((base * M).sum(axis=2), 1e-300)
    order = np.argsort(-score, axis=None)
    flat = [(int(i // ne), int(i % ne)) for i in order]
    tot = score.sum()
    lines = [f"calibration tokens {tokens:.0f} from {len(cals)} files; total score {tot:.4e}",
             "coverage of the total score by the top N experts (cumulative):"]
    cum = np.cumsum(score.ravel()[order])
    for n in (80, 160, 256, 320, 640, 1280, 2560, 5120):
        lines.append(f"  top {n:5d}: {100 * cum[n - 1] / tot:6.2f}%  (random {n}: {100 * n / (L * ne):5.2f}% expected)")
    ls = score.sum(axis=1)
    best = int(np.argmax(ls))
    lines.append(f"best whole layer: {best} ({100 * ls[best] / tot:.2f}% of the total); layer shares top 5: " +
                 ", ".join(f"L{l} {100 * ls[l] / tot:.2f}%" for l in np.argsort(-ls)[:5]))
    lines.append(f"selection count per expert: min {S[:, :, 0].min():.0f} median {np.median(S[:, :, 0]):.0f} max {S[:, :, 0].max():.0f}; "
                 f"experts never selected: {(S[:, :, 0] == 0).sum()}")
    lines.append(f"median relative output change per expert ||dW a||^2/||W a||^2: {np.median(rel):.3e}")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    with open(os.path.join(out, "rank.tsv"), "w") as f:
        f.write("rank\tlayer\texpert\tscore\tselections\tcum_share\n")
        for r, (l, e) in enumerate(flat):
            f.write(f"{r}\t{l}\t{e}\t{score[l, e]:.6e}\t{S[l, e, 0]:.0f}\t{cum[r] / tot:.6f}\n")
    rs = np.random.default_rng(1414)
    for n in (80, 160, 256, 320, 1280):
        open(os.path.join(out, f"top{n}.set"), "w").write("".join(f"{l} {e}\n" for l, e in flat[:n]))
        pick = rs.choice(L * ne, n, replace=False)
        open(os.path.join(out, f"rand{n}.set"), "w").write("".join(f"{int(i // ne)} {int(i % ne)}\n" for i in sorted(pick)))
    open(os.path.join(out, f"layer{best}.set"), "w").write(f"{best} *\n")
    open(os.path.join(out, "all.set"), "w").write("*\n")


if __name__ == "__main__":
    main()
