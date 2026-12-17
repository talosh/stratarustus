#!/usr/bin/env python3
"""Exact gate between two strata-wm binaries: the emitted token ids of the same requests, greedy and seeded sampled.

usage: ids_ab.py <old strata-wm> <new strata-wm> <trunk.gguf> <ple.gguf> <out dir> [--keys "lenient=0"] [--ctx 98304]
Fixtures: token files in $FX (default /nvme/stratarustus-data/ctx): src/src-8k.tokens, mix-8k.tokens.

Each binary runs in its own `--serve` process (one after the other; set the same environment for both). Requests:
a short prompt, a 1,500- and a 4,200-token prompt, a continuation of the last (prefix reuse), the short prompt again
(state reset after a long one); each greedy and sampled (temperature 1, top_k 20, top_p 0.95, fixed seed). --keys
adds request keys to every request (e.g. to check that an opt-in option at its neutral value changes nothing).
Prints one line per request (same / DIFF at token i) and exits 1 on any difference.
"""
import argparse
import json
import os
import subprocess
import sys

FX = os.environ.get("FX", "/nvme/stratarustus-data/ctx")


def toks(p):
    return [int(x) for x in open(p).read().split(",") if x.strip()]


def run(exe, trunk, ple, ctx, keys, log):
    src, mix = toks(f"{FX}/src/src-8k.tokens"), toks(f"{FX}/mix-8k.tokens")
    reqs = [("short96", src[:96], 48), ("mix1500", mix[:1500], 64), ("mix4200", mix[2000:6200], 64),
            ("resume", mix[2000:6200] + src[:300], 64), ("short96_again", src[:96], 48)]
    env = dict(os.environ)
    env.setdefault("WM_Q8_PLANES", "1")  # as production: verify windows need the planar weights
    env.setdefault("WM_GRAPH", "1")
    p = subprocess.Popen([exe, "--serve", "--max-context", str(ctx), trunk, ple], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, bufsize=1, env=env)

    def gen(ids, n, k):
        p.stdin.write(f"GEN {n} {k} {keys} " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        out = []
        for line in p.stdout:
            if line.startswith("T "):
                out.append(int(line.split()[1]))
            elif line.startswith("ERR"):
                raise RuntimeError(line.strip())
            elif line.startswith("DONE"):
                return out
        raise RuntimeError(f"{exe} ended (see {log})")

    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        raise RuntimeError(f"{exe} did not start (see {log})")
    r = {}
    for mode, k in (("greedy", ""), ("sampled", "temperature=1 top_k=20 top_p=0.95 seed=4242")):
        for name, ids, n in reqs:
            r[f"{mode}/{name}"] = gen(ids, n, k)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(120)
    return r


def main():
    ap = argparse.ArgumentParser()
    for a in ("old", "new", "trunk", "ple", "out"):
        ap.add_argument(a)
    ap.add_argument("--keys", default="")
    ap.add_argument("--ctx", type=int, default=98304)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    for tag, exe in (("old", a.old), ("new", a.new)):
        R[tag] = run(exe, a.trunk, a.ple, a.ctx, a.keys if tag == "new" else "", f"{a.out}/{tag}.log")
    json.dump(R, open(f"{a.out}/ids.json", "w"))
    bad = 0
    for k, x in R["old"].items():
        y = R["new"][k]
        if x == y:
            print(f"{k:24s} same ({len(x)} tokens)")
        else:
            bad += 1
            i = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            print(f"{k:24s} DIFF at token {i}")
    print("PASS: identical" if not bad else f"FAIL: {bad} requests differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
