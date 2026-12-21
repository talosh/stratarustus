#!/usr/bin/env python3
"""T058: what does a background compaction job cost the foreground, and how fast does it run idle?

    python3 bench/serve/bg_cost.py <strata-wm> <out.json> --arm name=[ENV=V,ENV=V] [--arm ...] [--order abba] [--reps 1]

Each letter of --order starts that arm's engine fresh and runs, on the same prompts:
  alone   a foreground GEN of 1500 sampled tokens (EOS banned) after a 30K-token prompt: decode t/s with no job
  idle    a background prefill job of ~30K tokens while the foreground is idle: job t/s (JDONE ms)
  loaded  the same foreground GEN with a second ~30K-token prefill job queued: decode t/s, and how many job tokens
          the job read while the foreground ran (JP lines)
  after   the rest of that job, idle
The foreground ids of every GEN must equal the arm's `alone` ids (the job never changes what the foreground says).
Defaults are production's (WM_BG_SHARE 0.25, WM_BG_CHUNK 128, WM_BG_CHUNK_IDLE 512, WM_BG_GAP_MS 40, WM_BG_WIN_ROWS 8).
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402

MD = "/nvme/stratarustus-data/models/qwen4-35b-a3b"
TRUNK, PLE = f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
NOEOS = "logit_bias=248046:-100,248044:-100"
J = lambda x: ",".join(map(str, x))


def run(exe, env_extra, log, tag):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", WM_Q8_PLANES="1", WM_GRAPH="1", WM_SPEC_LENIENT="0", _LOG=log, **env_extra)
    e = bt.Eng(exe, TRUNK, PLE, 147456, env)
    r = {}
    try:
        fgp = [7001] + bt.tokens(f"{bt.FX}/mix-32k.tokens")[:30000]
        fgq = f"temperature=1.0 top_k=20 top_p=0.95 seed=5 {NOEOS}"
        e.gen(fgp, 0, "prefill=1")
        a = e.gen(fgp, 1500, fgq)                      # the foreground alone (warm: its prompt is resident)
        r["alone_tps"], ref = a["decode_tps"], a["ids"]
        # idle job: ~30K tokens that share nothing with the foreground
        jb1 = [8001] + bt.tokens(f"{bt.FX}/mix-64k.tokens")[:30000]
        t = time.monotonic()
        d = e.job(f"JOB i1 prefill {J(jb1)}")
        wall = time.monotonic() - t
        jd = d[-1].split()
        r["idle_job"] = {"tokens": len(jb1), "wall_s": round(wall, 2), "tps": round(len(jb1) / wall), "jdone": d[-1]}
        # loaded: the foreground again (resumes its own state) with a second job queued
        jb2 = [8002] + bt.tokens(f"{bt.FX}/mix-64k.tokens")[30000:60000]
        log = []
        e.send(f"JOB l1 prefill {J(jb2)}")
        t0 = time.monotonic()
        g = e.gen(fgp, 1500, fgq, log=log)
        t1 = time.monotonic()
        jp = [l.split() for l in g["jlines"] if l.startswith("JP l1")]
        fed = int(jp[-1][2]) if jp else 0
        r["loaded"] = {"tps": g["decode_tps"], "same_ids": g["ids"] == ref, "job_tokens_during": fed, "fg_wall_s": round(t1 - t0, 2),
                       "job_tps_during": round(fed / (t1 - t0))}
        t = time.monotonic()
        e.until(lambda l: l.startswith("JDONE l1"), 600, what="JDONE l1")
        r["after_s"] = round(time.monotonic() - t, 2)
        r["loaded"]["job_total_s"] = round(time.monotonic() - t0, 2)
        r["stat"] = e.stat()
    finally:
        e.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("out")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--order", default="ab")
    ap.add_argument("--reps", type=int, default=1)
    a = ap.parse_args()
    arms = {}
    for s in a.arm:
        n, _, v = s.partition("=")
        arms[n] = dict(x.split("=", 1) for x in v.split(",") if x)
    res = []
    for rep in range(a.reps):
        for i, n in enumerate(a.order):
            r = run(a.exe, arms[n], f"{a.out}.{rep}{i}{n}.log", n)
            r.update(arm=n, env=arms[n], rep=rep)
            res.append(r)
            print(n, arms[n], "alone", round(r["alone_tps"], 1), "| idle job", r["idle_job"]["tps"], "t/s |",
                  "loaded fg", round(r["loaded"]["tps"], 1), "t/s", f"({r['loaded']['tps'] / r['alone_tps'] - 1:+.1%})",
                  "job read", r["loaded"]["job_tokens_during"], "tok meanwhile", "| ids same", r["loaded"]["same_ids"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("\narm   idle job t/s   fg loaded vs alone   job tokens during fg   job total s")
    for n in sorted(arms):
        rs = [r for r in res if r["arm"] == n]
        print(f"{n:4s}  {statistics.median(r['idle_job']['tps'] for r in rs):10.0f}   {statistics.median(r['loaded']['tps'] / r['alone_tps'] - 1 for r in rs):+18.1%}   "
              f"{statistics.median(r['loaded']['job_tokens_during'] for r in rs):20.0f}   {statistics.median(r['loaded']['job_total_s'] for r in rs):10.1f}   {arms[n]}")


if __name__ == "__main__":
    main()
