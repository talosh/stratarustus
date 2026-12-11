#!/usr/bin/env python3
"""Q6F-D2: MTP depth / chain-cut sweep over decode workloads in one `strata-wm --serve` process.

usage: mtp_sweep.py <workload dir> <out dir> [--exe ...] [--new 256] [--reps 2] [--depths 0,1,2,3,4,5]
                    [--mins 0,0.3,0.5,0.7] [--max-context 40000]
Per (workload, config, rep): emitted tokens, decode ms, windows (drafted, accepted) from the DONE line. Every config's
ids must equal plain greedy (depth 0) on the same workload (L5). Configs interleave within each rep.
Writes <out>/rows.tsv and <out>/summary.json.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "serve"))
import proto  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wl")
    ap.add_argument("out")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--depths", default="0,1,2,3,4,5")
    ap.add_argument("--mins", default="0,0.3,0.5,0.7")
    ap.add_argument("--max-context", type=int, default=40000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wls = sorted(f[:-7] for f in os.listdir(a.wl) if f.endswith(".tokens"))
    if a.only:
        wls = [w for w in wls if w in a.only.split(",")]
    ids = {w: [int(x) for x in open(os.path.join(a.wl, w + ".tokens")).read().split(",")] for w in wls}
    cfgs = [(0, 0.0)] + [(d, m) for d in map(int, a.depths.split(",")) if d > 0 for m in map(float, a.mins.split(","))]
    rows = []
    ref = {}
    with proto.Engine(exe=a.exe, max_context=a.max_context, extra_args=["--no-embed"], log=os.path.join(a.out, "engine.log")) as en:
        for rep in range(a.reps):
            for w in wls:
                for d, m in (cfgs if rep % 2 == 0 else cfgs[::-1]):
                    r = en.gen(ids[w], a.new, f"mtp_depth={d} mtp_min={m}")
                    if r["done"] is None:
                        print("ERR", w, d, m, r["err"])
                        continue
                    made, dec_ms, acc, dr = int(r["done"][0]), float(r["done"][3]), int(r["done"][5]), int(r["done"][6])
                    if (w, 0) not in ref and d == 0:
                        ref[(w, 0)] = r["tokens"]
                    same = r["tokens"] == ref.get((w, 0), r["tokens"])
                    row = {"wl": w, "depth": d, "min": m, "rep": rep, "made": made, "dec_ms": dec_ms, "tps": made / (dec_ms / 1e3) if dec_ms else 0,
                           "accepted": acc, "drafted": dr, "same_as_greedy": same}
                    rows.append(row)
                    print(f"{w:8s} d{d} m{m:.1f} r{rep}: {row['tps']:6.1f} t/s  acc {acc}/{dr}  same={same}", flush=True)
    with open(os.path.join(a.out, "rows.tsv"), "w") as f:
        f.write("wl\tdepth\tmin\trep\tmade\tdec_ms\ttps\taccepted\tdrafted\tsame\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in ("wl", "depth", "min", "rep", "made", "dec_ms", "tps", "accepted", "drafted", "same_as_greedy")) + "\n")
    summ = {}
    for w in wls:
        for d, m in cfgs:
            v = [r["tps"] for r in rows if r["wl"] == w and r["depth"] == d and r["min"] == m]
            if v:
                summ[f"{w}/d{d}/m{m}"] = statistics.median(v)
    # geometric mean over workloads per config
    gm = {}
    for d, m in cfgs:
        v = [summ.get(f"{w}/d{d}/m{m}") for w in wls]
        if all(v):
            gm[f"d{d}/m{m}"] = statistics.geometric_mean(v)
    json.dump({"per_workload": summ, "geomean": gm, "all_same": all(r["same_as_greedy"] for r in rows)}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    best = sorted(gm.items(), key=lambda kv: -kv[1])[:6]
    print("geomean best:", best, "all identical to greedy:", all(r["same_as_greedy"] for r in rows))


if __name__ == "__main__":
    main()
