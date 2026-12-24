#!/usr/bin/env python3
"""UR5K-2: 3 against 5 drafts per step at temperature 1 (thinking replies), alternating per request in one engine: depth_t1.py <strata-wm> <out.json>"""
import json, os, pathlib, subprocess, sys
root = pathlib.Path(__file__).resolve().parents[2]
MD, FX = os.environ["MD"], os.environ["FX"]
ids = lambda f: [int(x) for x in open(f).read().replace("\n", ",").split(",") if x.strip()]
P = {n: ids(root / f"bench/m5/prompts/{n}.ids") for n in ("l4-prose", "l4-code1", "l4-json")}
P["src-6k"] = ids(f"{FX}/src/src-8k.tokens")[:6000]
p = subprocess.Popen([sys.argv[1], "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf",
                      f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=open(sys.argv[2] + ".log", "w"), text=True, bufsize=1, env={**os.environ, "WM_MTP_DEPTH": "5"})
def until(first):
    for l in p.stdout:
        w = l.split()
        if w and w[0] == "ERR": raise SystemExit(l)
        if w and w[0] == first: return w
    raise SystemExit("engine gone")
until("READY")
R = []
n = 0
for seed in range(1, 7):
    for name, pr in P.items():
        for d in ((3, 5) if n % 2 == 0 else (5, 3)):
            p.stdin.write(f"GEN 300 mtp_depth={d} temperature=1.0 top_k=20 top_p=0.95 seed={seed} {','.join(map(str, [2500 + n] + pr))}\n"); p.stdin.flush()
            w = until("DONE")
            R.append({"d": d, "prompt": name, "seed": seed, "made": int(w[1]), "ms": float(w[4]), "acc": int(w[6]), "drafted": int(w[7])})
        n += 1
p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(timeout=60)
json.dump(R, open(sys.argv[2], "w"))
sp = lambda rs: sum(r["made"] for r in rs) / sum(r["ms"] for r in rs) * 1000
for name in [*P, "all"]:
    a, b = ([r for r in R if r["d"] == d and name in (r["prompt"], "all")] for d in (3, 5))
    print(f"{name:9} 3: {sp(a):6.1f} t/s   5: {sp(b):6.1f} t/s   {(sp(b) / sp(a) - 1) * 100:+.1f}%   drafts kept {sum(r['acc'] for r in a) / sum(r['drafted'] for r in a):.0%} / {sum(r['acc'] for r in b) / sum(r['drafted'] for r in b):.0%}")
x = {(r["prompt"], r["seed"], r["d"]): r["made"] / r["ms"] for r in R}
print("5 faster in", sum(x[k[0], k[1], 5] > x[k[0], k[1], 3] for k in x if k[2] == 3), "of", len(x) // 2, "pairs")
