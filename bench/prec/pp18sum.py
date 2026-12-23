#!/usr/bin/env python3
"""PP-18 summary: per prompt MTP acceptance (accepted / proposed), tokens per window, decode t/s for int8 / x2f / split,
and paired comparisons over prompts: sign test and bootstrap (over prompts) of the pooled acceptance difference and
of the geometric-mean decode ratio. Includes ppspeed6's MTP rows (src-8k / 32k / 96k / 112k).
usage: pp18sum.py [run dirs...]   (default bench/runs/pp18 bench/runs/ppspeed6)"""
import csv, glob, math, statistics as st, sys, collections, random
from math import comb
runs = sys.argv[1:] or ["bench/runs/pp18", "bench/runs/ppspeed6"]
d = collections.defaultdict(list)
for run in runs:
    for f in glob.glob(f"{run}/*/*/rows.tsv"):
        arm = f.split("/")[-2]
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r["arm"] == "mtp":
                d[(r["tag"].rsplit("-", 2)[0], arm)].append(r)
arms = ["int8", "x2f", "split"]
prompts = sorted({p for p, a in d if all((p, b) in d for b in arms)}, key=lambda p: min(int(r["n"]) for r in d[(p, "x2f")]))
def cell(p, a):
    rs = d[(p, a)]
    acc, pro = int(rs[0]["accepted"]), int(rs[0]["proposed"])
    det = len({(r["accepted"], r["proposed"], r["ids_head"]) for r in rs}) == 1
    return dict(acc=acc, pro=pro, rate=acc / pro, tpw=int(rs[0]["new"]) / max(1, int(rs[0]["windows"])),
                tps=st.median(float(r["decode_tps"]) for r in rs), n=len(rs), det=det, ntok=int(rs[0]["n"]))
C = {(p, a): cell(p, a) for p in prompts for a in arms}
print(f"{'prompt':10} {'tokens':>7} | " + " | ".join(f"{a:>5} acc   tok/win  t/s  " for a in arms) + "| det")
for p in prompts:
    print(f"{p:10} {C[(p,'x2f')]['ntok']:7d} | " + " | ".join(
        f"{C[(p,a)]['rate']*100:5.1f}% {C[(p,a)]['tpw']:6.2f} {C[(p,a)]['tps']:6.1f}" for a in arms) + " | " +
        ("ok" if all(C[(p, a)]["det"] for a in arms) else "NONDET"))
def paired(a, b):
    diffs = [C[(p, a)]["rate"] - C[(p, b)]["rate"] for p in prompts]
    up, dn = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs); n = up + dn
    k = min(up, dn); ps = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    pool = lambda ps_: sum(C[(p, a)]["acc"] for p in ps_) / sum(C[(p, a)]["pro"] for p in ps_) - sum(C[(p, b)]["acc"] for p in ps_) / sum(C[(p, b)]["pro"] for p in ps_)
    lr = lambda ps_: sum(math.log(C[(p, a)]["tps"] / C[(p, b)]["tps"]) for p in ps_) / len(ps_)
    rng = random.Random(7); bp, bl = [], []
    for _ in range(4000):
        s = [rng.choice(prompts) for _ in prompts]; bp.append(pool(s)); bl.append(lr(s))
    bp.sort(); bl.sort(); q = lambda v, f: v[int(f * (len(v) - 1))]
    print(f"{a} - {b}: acceptance pooled {pool(prompts)*100:+.2f} pts (95% CI {q(bp,.025)*100:+.2f} .. {q(bp,.975)*100:+.2f}); "
          f"per prompt higher {up} / lower {dn}, sign test p = {ps:.3f}; mean |diff| {st.mean(abs(x) for x in diffs)*100:.1f} pts; "
          f"MTP decode {100*(math.exp(lr(prompts))-1):+.1f}% (95% CI {100*(math.exp(q(bl,.025))-1):+.1f} .. {100*(math.exp(q(bl,.975))-1):+.1f})")
print(f"\n{len(prompts)} prompts")
paired("split", "x2f"); paired("int8", "x2f"); paired("split", "int8")
