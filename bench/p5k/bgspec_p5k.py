#!/usr/bin/env python3
"""UP5K-2: background generation with and without speculation (WM_BG_SPEC) on the P5000s, engine idle and beside a reply.

    bgspec_p5k.py <strata-wm> <out.json> [order, default 0110]      ($FX fixtures, $MD model directory; production's env from the caller)
"""
import json, os, statistics as st, subprocess, sys, time

FX, MD = os.environ["FX"], os.environ["MD"]
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().split(",") if x.strip()]
mix, src = toks("mix-8k.tokens"), toks("src/src-8k.tokens")
big = toks("mix-32k.tokens")
j = lambda x: ",".join(map(str, x))
SAMP = "temperature=0.6 top_p=0.95 top_k=20 seed=3"


def run(exe, spec, log):
    env = dict(os.environ, WM_BG_SPEC=spec)
    p = subprocess.Popen([exe, "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf",
                          f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(log, "w"), text=True, bufsize=1, env=env)
    say = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
    seen = {"jt": [], "t": []}

    def until(first):
        for line in p.stdout:
            w = line.split()
            if not w:
                continue
            if w[0] == "JT":
                seen["jt"].append(time.monotonic())
            if w[0] == "T":
                seen["t"].append(time.monotonic())
            if w[0] in ("ERR", "JERR"):
                raise SystemExit(line)
            if w[0] == first:
                return w
        raise SystemExit("engine gone")

    until("READY")
    r = {}
    say(f"JOB a gen 600 {SAMP} {j(mix[:6000] + [198])}")
    until("JDONE")
    n = seen["jt"]
    r["idle_tps"] = (len(n) - 1) / (n[-1] - n[0])
    fg = big[8000:20000]
    say(f"GEN 1 {j(fg)}")
    until("DONE")
    say(f"GEN 400 temperature=0.98 top_k=20 top_p=0.95 seed=5 {j(fg + [198])}")
    until("DONE")
    r["fg_alone_tps"] = 399 / (seen["t"][-1] - seen["t"][-400]) if len(seen["t"]) >= 400 else None
    for share in ("0.25", "0.75"):
        seen["jt"].clear()
        say(f"JSHARE {share}")
        say(f"JOB s{share[2:]} gen 3000 {SAMP} {j(src[:5000] + [int(share[2:])])}")
        until("JT")
        seen["jt"].clear(), seen["t"].clear()
        say(f"GEN 400 temperature=0.98 top_k=20 top_p=0.95 seed=6 {j(fg + [198, 785])}")
        until("DONE")
        t = seen["t"]
        inside = [x for x in seen["jt"] if t[0] <= x <= t[-1]]
        r[f"job_tps_{share}"] = len(inside) / (t[-1] - t[0])
        r[f"fg_tps_{share}"] = (len(t) - 1) / (t[-1] - t[0])
        say(f"JSTOP s{share[2:]}")
        until("JDONE")
    say("QUIT")
    p.wait(timeout=120)
    return r


exe, out = sys.argv[1:3]
runs = []
for i, s in enumerate(sys.argv[3] if len(sys.argv) > 3 else "0110"):
    runs.append((s, run(exe, s, f"{out}.{i}-{s}.log")))
    print(s, {k: round(v, 1) for k, v in runs[-1][1].items() if v}, flush=True)
json.dump(runs, open(out, "w"), indent=1)
for k in runs[0][1]:
    a, b = ([r[k] for s, r in runs if s == x and r[k]] for x in "01")
    if a and b:
        print(f"{k:16} off {st.median(a):6.1f}  on {st.median(b):6.1f}  {100 * (st.median(b) / st.median(a) - 1):+.1f}%")
