#!/usr/bin/env python3
"""T028 / T029: what a chat turn waits for its first token, old engine (or settings) against new.

    MD=<model dir> GPU_LOCK=<lock> python3 bench/serve/turn_latency.py <32k .tokens file> <arm>... [--ctx N] [--out DIR]

An arm is name=binary[,ENV=val...]; arms run in the order given (ABBA: give them as a b b a). Each starts the engine, reads a 30K
conversation, then short turns as the live server sends them (new text, then <|im_start|> and three tokens), greedy and sampled,
then unrelated short prompts. Reply ids and top-5 logprob lines are compared between arms.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time

MD, LOCK = os.environ["MD"], os.environ["GPU_LOCK"]
W = [f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]
IM = 248045
NEW = [4, 8, 12, 20, 40, 64, 100, 200, 400]


class Eng:
    def __init__(self, exe, env, ctx):
        e = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", **env}
        self.err = open(os.devnull if "ERRLOG" not in os.environ else os.environ["ERRLOG"], "a")
        self.p = subprocess.Popen(["flock", LOCK, exe, "--serve", "--max-context", str(ctx), "--no-embed", "--vision", *W], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, env=e)
        for l in self.p.stdout:
            if l.startswith("READY"):
                return
        sys.exit("engine did not start")

    def gen(self, ids, new, opt=""):
        t0 = time.perf_counter()
        self.p.stdin.write(f"GEN {new} {opt} {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks, lps, first, res = [], [], None, 0
        for l in self.p.stdout:
            w = l.split()
            if w[0] == "T":
                first = first or time.perf_counter() - t0
                toks.append(int(w[1]))
            elif w[0] == "LP":
                lps.append(l.strip())
            elif w[0] == "RESUME":
                res = int(w[1])
            elif w[0] == "ERR":
                sys.exit(l)
            elif w[0] == "DONE":
                return dict(ttft=(first or 0) * 1e3, prompt=float(w[3]), decode=float(w[4]), toks=toks, lps=lps, resumed=res)
        sys.exit("engine ended")

    def quit(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        self.p.wait(120)


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in o.split()]


def arm(exe, env, t, ctx):
    g, rows = Eng(exe, env, ctx), []
    sampled = "temperature=1 top_k=20 top_p=0.95 seed=11"
    c = t[:30000]
    r = g.gen(c + [IM] + t[100:103], 32)
    rows.append(("first 30K", r))
    c = c + [IM] + t[100:103] + r["toks"]
    at = 30100
    for rep in range(2):
        for k in NEW:
            for mode, opt in (("greedy", ""), ("sampled", sampled)) if k <= 64 else (("greedy", ""),):
                q = c + t[at:at + k] + [IM] + t[100:103]
                r = g.gen(q, 24, opt)
                assert r["resumed"] >= len(c) - 1, (r["resumed"], len(c))
                rows.append((f"turn +{k} {mode}", r))
                c, at = q + r["toks"], at + k
    rows.append(("turn +12 logprobs", g.gen(c + t[at:at + 12] + [IM] + t[100:103], 24, "logprobs=5")))
    for rep in range(3):
        for k in (40, 400):
            q = t[1000 * rep + k:1000 * rep + 2 * k] + [IM] + t[100:103]
            rows.append((f"fresh {k}", g.gen(q, 24)))
    rows.append(("fresh 40 logprobs", g.gen(t[7000:7040] + [IM] + t[100:103], 24, "logprobs=5")))
    v = vram()
    g.quit()
    return rows, v


def main():
    a = sys.argv[1:]
    ctx, out = 147456, None
    if "--ctx" in a:
        i = a.index("--ctx"); ctx = int(a[i + 1]); del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    t = [int(x) for x in open(a[0]).read().split(",")]
    res, mem = {}, {}
    for s in a[1:]:
        name, v = s.split("=", 1)
        exe, *env = v.split(",")
        rows, m = arm(exe, dict(x.split("=", 1) for x in env), t, ctx)
        res.setdefault(name, []).append(rows)
        mem.setdefault(name, []).append(m)
    names = list(res)
    labels = list(dict.fromkeys(l for l, _ in res[names[0]][0]))
    print("median time to the first token, ms (decode of the rest, t/s)\n" + f"{'':22}" + "".join(f"{n:>20}" for n in names))
    for l in labels:
        cells = []
        for n in names:
            x = [r for run in res[n] for ll, r in run if ll == l]
            d = st.median((len(r["toks"]) - 1) / max(r["decode"], 1e-3) * 1e3 for r in x)
            cells.append(f"{st.median(r['ttft'] for r in x):9.1f} ({d:6.1f})")
        print(f"{l:22}" + "".join(f"{c:>20}" for c in cells))
    print("VRAM at the end, MiB:", mem)
    ref, bad = res[names[0]][0], 0
    for n in names:
        for j, run in enumerate(res[n]):
            d = [l for (l, x), (_, y) in zip(ref, run) if x["toks"] != y["toks"]]
            lp = [l for (l, x), (_, y) in zip(ref, run) if x["lps"] != y["lps"]]
            bad += len(d) + len(lp)
            print(f"{n} run {j}: ids differ from {names[0]} run 0 in {d or 'none'}; logprob lines in {lp or 'none'}")
    if out:
        os.makedirs(out, exist_ok=True)
        json.dump(dict(arms=a[1:], ctx=ctx, res=res, vram=mem), open(f"{out}/turns.json", "w"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
