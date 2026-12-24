#!/usr/bin/env python3
"""UR5K-6: sampled replies (T 1) of several engines, one process at a time: reply_ab.py <out.json> <order, e.g. abccba> a=EXE[,ENV=V..] b=..
$FX fixtures, $MD model directory, $CFG production's config (its env and context). Replies on an empty context and behind 32K tokens; the first two arms with
the same tokens are reported as equal."""
import json, os, pathlib, subprocess, sys, time
root = pathlib.Path(__file__).resolve().parents[2]
MD, FX, cfg = os.environ["MD"], os.environ["FX"], json.load(open(os.environ["CFG"]))
ids = lambda f: [int(x) for x in open(f).read().replace("\n", ",").split(",") if x.strip()]
P = {n: ids(root / f"bench/m5/prompts/{n}.ids") for n in ("l4-prose", "l4-code1", "l4-json")}
P["src"] = ids(f"{FX}/src/src-8k.tokens")[:900]
big, out, order = ids(f"{FX}/mix-32k.tokens"), sys.argv[1], sys.argv[2]
arms = {a.split("=", 1)[0]: a.split("=", 1)[1].split(",") for a in sys.argv[3:]}
R = []
for k, a in enumerate(order):
    env = {**os.environ, **{x: v for x, v in cfg["env"].items() if x.startswith(("WM_", "CUDA_"))}, **dict(e.split("=", 1) for e in arms[a][1:])}
    p = subprocess.Popen([arms[a][0], "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{out}.{k}{a}.log", "w"), text=True, bufsize=1, env=env)
    def until(first):
        got = []
        for l in p.stdout:
            w = l.split()
            if w and w[0] == "ERR": raise SystemExit(l)
            if w and w[0] == "T": got.append(int(w[1]))
            if w and w[0] == first: return w, got
        raise SystemExit(f"engine gone, see {out}.{k}{a}.log")
    until("READY")
    def gen(n, x, key=""):
        p.stdin.write(f"GEN {n} {key} {','.join(map(str, x))}\n".replace("  ", " ")); p.stdin.flush(); return until("DONE")
    gen(40, [77] + P["l4-prose"])
    for ctx, pre in (("empty", []), ("32K", big)):
        if pre: gen(1, pre + [198])
        for seed in (1, 2):
            for name, x in P.items():
                w, got = gen(260, pre + [198, 2500 + seed] + x, f"temperature=1.0 top_k=20 top_p=0.95 seed={seed}")
                R.append(dict(arm=a, run=k, ctx=ctx, prompt=name, seed=seed, made=int(w[1]), ms=float(w[4]), acc=int(w[6]), drafted=int(w[7]), tokens=got))
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(timeout=60)
    print(k, a, {c: round(1e3 * sum(r["made"] for r in R if r["run"] == k and r["ctx"] == c) / sum(r["ms"] for r in R if r["run"] == k and r["ctx"] == c), 1) for c in ("empty", "32K")}, flush=True)
json.dump(R, open(out, "w"))
key = lambda r: (r["ctx"], r["prompt"], r["seed"])
for a in arms:
    for c in ("empty", "32K"):
        v = [r for r in R if r["arm"] == a and r["ctx"] == c]; b = [r for r in R if r["arm"] == order[0] and r["ctx"] == c]
        sp = lambda q: 1e3 * sum(r["made"] for r in q) / sum(r["ms"] for r in q)
        print(f"{a} {c:6} {sp(v):6.1f} t/s  {sp(v) / sp(b) - 1:+6.1%}  drafts kept {sum(r['acc'] for r in v) / max(1, sum(r['drafted'] for r in v)):.0%}")
    T = {key(r): r["tokens"] for r in R if r["arm"] == order[0]}; mine = {key(r): r["tokens"] for r in R if r["arm"] == a}
    print(f"{a}: {sum(mine[q] == T[q] for q in T)} of {len(T)} replies equal {order[0]}'s")
