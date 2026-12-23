#!/usr/bin/env python3
"""T063: the fixed cost of a prompt pass. A 30K-token conversation is resident; turns of N new tokens (text of the same
fixtures, each request extending the previous one, so the engine resumes) are timed: prompt_ms from the engine's DONE line.

    python3 bench/serve/pf_overhead.py <strata-wm> <out.json> --arm name=[ENV=V,...] [--arm ...] [--order abba]

Reply ids of every turn (2 new tokens, greedy) must be equal across arms. WM_PF_TIME=1 is set: the engine's [pf] lines
(stage / scratch / run / release / stage end, ms) go to the arm's log.
"""
import argparse, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402

MD = "/nvme/stratarustus-data/models/qwen4-35b-a3b"
TRUNK, PLE = f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
NS = [48, 64, 128, 256, 512, 1024, 2048, 4096]


def run(exe, extra, log):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", WM_Q8_PLANES="1", WM_GRAPH="1", WM_SPEC_LENIENT="0", WM_PF_TIME="1", _LOG=log, **extra)
    e = bt.Eng(exe, TRUNK, PLE, 147456, env)
    src = [9001] + bt.tokens(f"{bt.FX}/mix-64k.tokens")
    out = {"ms": {}, "ids": {}}
    try:
        for rnd in range(2):  # round 0 warms (graphs, pools), round 1 is measured
            cur, ptr = src[:30000], 30000
            e.gen(cur, 0, "prefill=1")
            for n in NS:
                cur = cur + src[ptr:ptr + n]         # n new tokens after the conversation and the reply it got
                ptr += n
                g = e.gen(cur, 2)
                cur = cur + g["ids"]
                if rnd == 1:
                    out["ms"][n] = float(g["done"][3])
                    out["ids"][n] = g["ids"]
                    out.setdefault("resume", {})[n] = g["resume"]
    finally:
        e.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe"); ap.add_argument("out")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--order", default="abba")
    a = ap.parse_args()
    arms = {}
    for s in a.arm:
        n, _, v = s.partition("=")
        arms[n] = dict(x.split("=", 1) for x in v.split(",") if x)
    res, ref = [], None
    for i, n in enumerate(a.order):
        r = run(a.exe, arms[n], f"{a.out}.{i}{n}.log")
        ref = ref or r["ids"]
        r.update(arm=n, same_ids=r["ids"] == ref)
        res.append(r)
        print(n, arms[n], {k: round(v) for k, v in r["ms"].items()}, "ids same", r["same_ids"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("\nprompt ms per turn size (median over runs)")
    print("arm  " + " ".join(f"{n:>6}" for n in NS))
    for n in sorted(arms):
        rs = [r for r in res if r["arm"] == n]
        print(f"{n:4s} " + " ".join(f"{statistics.median(r['ms'][k] for r in rs):6.0f}" for k in NS), arms[n])


if __name__ == "__main__":
    main()
