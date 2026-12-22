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
        gp = bt.gap_stats(g["gaps"])
        r["alone_gaps"] = bt.gap_stats(a["gaps"])
        r["loaded"] = {"tps": g["decode_tps"], "same_ids": g["ids"] == ref, "job_tokens_during": fed, "fg_wall_s": round(t1 - t0, 2),
                       "job_tps_during": round(fed / (t1 - t0)), "gaps": gp}
        t = time.monotonic()
        e.until(lambda l: l.startswith("JDONE l1"), 600, what="JDONE l1")
        r["after_s"] = round(time.monotonic() - t, 2)
        r["loaded"]["job_total_s"] = round(time.monotonic() - t0, 2)
        # arrival: a normal short turn (the conversation so far, the reply it got, a 2-token tail; 4 new tokens) arrives at
        # spaced moments while an idle background job runs, each extending the engine's resident state so that it resumes;
        # time to its first token
        jb3 = [8003] + bt.tokens(f"{bt.FX}/mix-64k.tokens")[:60000]
        e.gen(fgp, 0, "prefill=1")
        e.send(f"JOB a1 prefill {J(jb3)}")
        ttft, finished, cur = [], False, list(fgp)
        for k in range(8):
            time.sleep(0.9 + 0.13 * k)
            cur = cur + [198, 785 + k]
            g2 = e.gen(cur, 4)
            ttft.append(round(g2["ttft_s"] * 1e3))
            r.setdefault("arrive_resume", []).append(g2["resume"])
            cur = cur + g2["ids"]
            finished = finished or any(l.startswith("JDONE a1") for l in g2["jlines"])
        if not finished:
            e.until(lambda l: l.startswith("JDONE a1"), 600, what="JDONE a1")
        r["arrive_ttft_ms"] = ttft
        # short replies: 14 resumed turns of 150 new tokens each (a tool-call reply), back to back, alone and with a 60K-token
        # job queued; throughput = tokens / wall including each turn's first-token wait
        def turns(cur, k, tag):
            t0, made, firsts = time.monotonic(), 0, []
            for i in range(k):
                cur = cur + [198, 785 + i]
                g3 = e.gen(cur, 150, f"temperature=1.0 top_k=20 top_p=0.95 seed={20 + i} {NOEOS}")
                made += len(g3["ids"]); cur = cur + g3["ids"]; firsts.append(g3["ttft_s"])
                if any(l.startswith("JDONE sh1") for l in g3["jlines"]):
                    r["short_job_finished"] = True
            return cur, made / (time.monotonic() - t0), sorted(firsts)[len(firsts) // 2]
        base = [7003] + bt.tokens(f"{bt.FX}/mix-32k.tokens")[:30000]
        e.gen(base, 0, "prefill=1")
        cur, r["short_alone_tps"], r["short_alone_ttft_s"] = turns(base, 14, "alone")
        jb4 = [8004] + bt.tokens(f"{bt.FX}/mix-64k.tokens")[:60000]
        e.send(f"JOB sh1 prefill {J(jb4)}")
        cur, r["short_loaded_tps"], r["short_loaded_ttft_s"] = turns(cur, 14, "loaded")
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
            json.dump(res, open(a.out + ".partial", "w"), indent=1)
            print(n, arms[n], "alone", round(r["alone_tps"], 1), "| idle job", r["idle_job"]["tps"], "t/s |",
                  "loaded fg", round(r["loaded"]["tps"], 1), "t/s", f"({r['loaded']['tps'] / r['alone_tps'] - 1:+.1%})",
                  "job read", r["loaded"]["job_tokens_during"], "tok meanwhile | token gap p95/p99/max ms", r["loaded"]["gaps"].get("p95_ms"), r["loaded"]["gaps"].get("p99_ms"), r["loaded"]["gaps"].get("max_ms"), "| ids same", r["loaded"]["same_ids"], "| arrival TTFT ms", r["arrive_ttft_ms"],
                  "| SHORT replies alone", round(r["short_alone_tps"], 1), "loaded", round(r["short_loaded_tps"], 1), f"({r['short_loaded_tps'] / r['short_alone_tps'] - 1:+.1%})", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("\narm   idle job t/s   fg loaded vs alone   job tokens during fg   job total s   gap p99 ms   gap max ms   TTFT median / max ms   short replies loaded vs alone")
    for n in sorted(arms):
        rs = [r for r in res if r["arm"] == n]
        print(f"{n:4s}  {statistics.median(r['idle_job']['tps'] for r in rs):10.0f}   {statistics.median(r['loaded']['tps'] / r['alone_tps'] - 1 for r in rs):+18.1%}   "
              f"{statistics.median(r['loaded']['job_tokens_during'] for r in rs):20.0f}   {statistics.median(r['loaded']['job_total_s'] for r in rs):10.1f}   "
              f"{statistics.median(r['loaded']['gaps'].get('p99_ms', 0) for r in rs):9.0f}   {statistics.median(r['loaded']['gaps'].get('max_ms', 0) for r in rs):9.0f}   "
              f"{statistics.median(statistics.median(r['arrive_ttft_ms']) for r in rs):8.0f} / {max(max(r['arrive_ttft_ms']) for r in rs):5.0f}   "
              f"{statistics.median(r['short_loaded_tps'] / r['short_alone_tps'] - 1 for r in rs):+19.1%}   {arms[n]}")


if __name__ == "__main__":
    main()
