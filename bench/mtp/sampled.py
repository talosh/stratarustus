#!/usr/bin/env python3
"""T035: decode speed of sampled requests under several draft settings, interleaved in one engine process.

    MD=<model dir> GPU_LOCK=<lock> python3 bench/mtp/sampled.py <workload dir> <out dir> --cfg "name:opts" ... [--exe BIN]
        [--sample "temperature=1 top_k=20 top_p=0.95"] [--new 256] [--seeds 3] [--deep <.tokens file>:<n>]

opts are per-request options (spec=0/1, draft_t=F, mtp_depth=N, mtp_min=F). Different settings draw different texts, so each cell
is total tokens / total decode time over the seeds, and settings are compared on the geometric mean over workloads. --deep puts
n tokens of a file in front of every prompt (as its own turn).
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "serve"))
import proto  # noqa: E402


BASE = int(os.environ.get("SEED0", "101"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wl")
    ap.add_argument("out")
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--sample", default="temperature=1 top_k=20 top_p=0.95")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--deep", default="")
    ap.add_argument("--env", default="")
    ap.add_argument("--max-context", type=int, default=40000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wls = sorted(f[:-7] for f in os.listdir(a.wl) if f.endswith(".tokens"))
    ids = {w: [int(x) for x in open(os.path.join(a.wl, w + ".tokens")).read().split(",")] for w in wls}
    wls = [w for w in wls if len(ids[w]) < 20000]
    pre = []
    if a.deep:
        f, n = a.deep.rsplit(":", 1)
        pre = [int(x) for x in open(f).read().split(",")][: int(n)]
    cfgs = [c.split(":", 1) for c in a.cfg]
    rows = []
    env = dict(x.split("=", 1) for x in a.env.split(",") if x)
    with proto.Engine(exe=a.exe, max_context=a.max_context, extra_args=["--no-embed"], env=env, log=os.path.join(a.out, "engine.log")) as en:
        # behind a long text the workload changes last: each change reads the text again
        cells = [(s, w) for w in wls for s in range(a.seeds)] if a.deep else [(s, w) for s in range(a.seeds) for w in wls]
        for s, w in cells:
            for name, opts in cfgs if s % 2 == 0 else cfgs[::-1]:
                samp = a.sample if a.sample != "greedy" else ""
                r = en.gen(pre + ids[w], a.new, f"{samp} seed={BASE + s} {opts}")
                if r["done"] is None:
                    sys.exit(f"ERR {w} {name} {r['err']}")
                d = r["done"]
                rows.append(dict(wl=w, cfg=name, seed=s, made=int(d[0]), ms=float(d[3]), acc=int(d[5]), drafted=int(d[6]), plen=int(d[1]), pms=float(d[2]), ids=r["tokens"]))
    json.dump(dict(args=vars(a), rows=rows), open(os.path.join(a.out, "rows.json"), "w"))
    names = [c[0] for c in cfgs]
    print(f"{'t/s (kept/drafted)':18}" + "".join(f"{n:>20}" for n in names))
    gm = {n: [] for n in names}
    for w in wls:
        line = f"{w:18}"
        for n in names:
            x = [r for r in rows if r["wl"] == w and r["cfg"] == n]
            tps = sum(r["made"] for r in x) / sum(r["ms"] for r in x) * 1e3
            gm[n].append(tps)
            line += f"{tps:10.1f} ({sum(r['acc'] for r in x) / max(1, sum(r['drafted'] for r in x)):.2f}) "
        print(line)
    g = {n: math.exp(sum(map(math.log, v)) / len(v)) for n, v in gm.items()}
    print(f"{'geomean':18}" + "".join(f"{g[n]:10.1f} ({100 * (g[n] / g[names[0]] - 1):+5.1f}%)" for n in names))


if __name__ == "__main__":
    main()
