#!/usr/bin/env python3
"""Summarise a rotation of bench/ctx/sweep.sh runs laid out as <run>/<block>/<arm>/rows.tsv: per context and arm the
median prefill t/s (MTP and greedy rows pooled), MTP and greedy decode t/s, acceptance, peak VRAM, and whether
greedy and MTP produced the same ids (ids_head) in every repeat. Percentages against the first arm.
usage: speedsum.py <run dir> <arm>..."""
import csv, glob, statistics as st, sys, collections
run, arms = sys.argv[1], sys.argv[2:]
d = collections.defaultdict(list)
for f in glob.glob(f"{run}/*/*/rows.tsv"):
    arm = f.split("/")[-2]
    for r in csv.DictReader(open(f), delimiter="\t"):
        d[(r["tag"].rsplit("-", 2)[0], arm)].append(r)
ctxs = sorted({k[0] for k in d}, key=lambda c: int(c.split("-")[-1].rstrip("k")))
med = lambda rs, c: st.median(float(r[c]) for r in rs if r[c])
print("| Context | Mode | Prefill t/s | MTP t/s (accepted / drafted) | Greedy t/s | Peak MiB (card 0 / 1) | greedy == MTP ids | runs |")
print("|---|---|---|---|---|---|---|---|")
for c in ctxs:
    base = None
    for a in arms:
        rs = d.get((c, a), [])
        if not rs: continue
        m = [r for r in rs if r["arm"] == "mtp"]; g = [r for r in rs if r["arm"] == "greedy"]
        v = (med(rs, "prefill_tps"), med(m, "decode_tps"), med(g, "decode_tps"))
        base = base or v
        pct = lambda i: "" if v is base else f" ({100 * v[i] / base[i]:.1f}%)"
        acc = sum(int(r["accepted"]) for r in m); pro = sum(int(r["proposed"]) for r in m)
        same = all(x["ids_head"] == y["ids_head"] for x in m for y in g)
        print(f"| {c.split('-')[-1].upper()} | {a} | {v[0]:.1f}{pct(0)} | {v[1]:.1f}{pct(1)} ({acc} / {pro}) | {v[2]:.2f}{pct(2)} | "
              f"{max(int(r['peak_used0']) for r in rs)} / {max(int(r['peak_used1']) for r in rs)} | {'yes' if same else 'NO'} | {len(m)} + {len(g)} |")
