#!/usr/bin/env python3
"""R5K-3, the short form: prompts read while something else holds the cards' memory, down to almost nothing free.

    squeeze_p5k.py <strata-wm> <out.json> [KEY=VALUE ...]        ($FX fixtures, $MD model directory, $CFG production's config for the env)

A parked conversation and a prepared one wait. A greedy reply, then a read ahead from a checkpoint and a reply after it, are asked with the cards' free
memory cut (libcuda allocations of this process) to each level of $LEVELS MiB. PASS: the engine lives, every request is answered or, below what a prompt can
be read in at all ($MAY_FAIL MiB), refused. The size of the prompt chunks follows the free memory and changes the rounding, so a greedy
reply is compared with another engine's at the same level ($REF: its out.json), and only reported against the one with free memory."""
import ctypes, json, os, subprocess, sys, time

FX, MD = os.environ["FX"], os.environ["MD"]
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().replace("\n", ",").split(",") if x.strip()]
big = toks("mix-32k.tokens") + toks("src/src-8k.tokens")
IM, NL = 248045, 198
LEVELS = [int(x) for x in os.environ.get("LEVELS", "0,400,250,150,80,30").split(",")]
MAY_FAIL = int(os.environ.get("MAY_FAIL", "0"))
TAKE = os.environ.get("TAKE") == "1"      # $LEVELS are MiB taken, not left: engines of different size in the same place

cu = ctypes.CDLL("libcuda.so.1")
def ck(r, what):
    if r:
        raise SystemExit(f"{what}: cuda error {r}")
ck(cu.cuInit(0), "init")
ctx = []
for d in (0, 1):
    c = ctypes.c_void_p()
    ck(cu.cuCtxCreate_v2(ctypes.byref(c), 0, d), "context")
    ctx.append(c)
held = [[], []]


def squeeze(level):                                                                     # leave MiB free per card (0: give everything back)
    free = []
    for d in (0, 1):
        ck(cu.cuCtxSetCurrent(ctx[d]), "current")
        for p in held[d]:
            ck(cu.cuMemFree_v2(p), "free")
        held[d].clear()
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        ck(cu.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)), "info")
        leave = max(4, (f.value >> 20) - level) if TAKE and level else level            # TAKE: level MiB taken away instead
        while leave and f.value > (leave + 2) << 20:
            p = ctypes.c_ulonglong()
            if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(min(f.value - (leave << 20), 64 << 20) >> 21 << 21)):
                break
            held[d].append(p)
            cu.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t))
        free.append(f.value >> 20)
    return free


def conv(at, n):
    out = []
    while len(out) < n:
        out += [IM, 200 + 100 * (len(out) // 1000 % 2), NL] + (big + big)[at + len(out):at + len(out) + 997]
    return out[:n]


exe, out = sys.argv[1:3]
env = {**os.environ, **{k: str(v) for k, v in json.load(open(os.environ["CFG"]))["env"].items()}, **dict(a.split("=", 1) for a in sys.argv[3:])}
p = subprocess.Popen([exe, "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out + ".log", "w"), text=True, bufsize=1, env=env)
R, t0 = [], time.monotonic()


def say(line, first, what, free=None):
    t, ids, end = time.monotonic(), [], None
    try:
        if line:
            p.stdin.write(line + "\n"), p.stdin.flush()
        for l in p.stdout:
            w = l.split()
            if w and w[0] == "T":
                ids.append(int(w[1]))
            if w and w[0] in ("ERR", "JERR", first):
                end = l.strip()[:150]
                break
    except BrokenPipeError:
        pass
    R.append({"what": what, "free": free, "ok": bool(end) and end.split()[0] == first, "end": end or "ENGINE GONE", "ids": ids, "s": round(time.monotonic() - t, 1)})
    print({k: v for k, v in R[-1].items() if k != "ids"}, flush=True)
    return end is not None


j = lambda x: ",".join(map(str, x))
alive = say("", "READY", "ready") and say(f"GEN 10 {j(conv(0, 9000))}", "DONE", "main (parked next)") and say(f"GEN 10 {j(conv(20000, 8000))}", "DONE", "side") \
    and say(f"JOB p prefill {j(conv(12000, 7000))}", "JDONE", "prepared")
same = True
for lv in LEVELS:
    c = conv(5000, 12000)
    for what, line in ((f"new, {lv} left", f"GEN 40 {j(c)}"), (f"read ahead, {lv} left", f"GEN 0 {j(c[:8003] + big[30000:35000])}"),
                       (f"reply, {lv} left", f"GEN 40 {j(c[:8003] + big[30000:35000] + [198])}")):
        if not alive:
            break
        if what.startswith("new"):
            squeeze(0)
            alive = say(f"GEN 5 {j(conv(26000, 6000))}", "DONE", "another in between")
        alive = alive and say(line, "DONE", what, squeeze(lv))
    squeeze(0)
for w in ("new", "reply"):
    x = [(r["what"], r["ids"]) for r in R if r["what"].startswith(w + ",") and r["ok"]]
    for n, i in x[1:]:
        if i != x[0][1]:
            print("other than with free memory (chunk size):", n, "at", next((k for k, (a, b) in enumerate(zip(i, x[0][1])) if a != b), "length"))
if os.environ.get("REF"):
    ref = {r["what"]: r["ids"] for r in json.load(open(os.environ["REF"]))["steps"] if r["ok"] and r["ids"]}
    both = [r for r in R if r["ok"] and r["ids"] and r["what"] in ref]
    unlike = sorted({r["what"] for r in both if r["ids"] != ref[r["what"]]})
    same = not unlike
    print(f"replies as the reference engine's: {len(both) - len(unlike)} of {len(both)}", unlike)
if alive:
    p.stdin.write("QUIT\n"), p.stdin.flush()
    p.wait(timeout=60)
else:
    p.wait(timeout=20)
bad = [r["what"] for r in R if not r["ok"] and not (r["free"] and min(r["free"]) <= MAY_FAIL)]
ok = alive and same and not bad and p.returncode == 0
json.dump({"ok": ok, "rc": p.returncode, "same": same, "steps": R}, open(out, "w"))
print("engine rc", p.returncode, "| replies as the reference's:", same, "| not answered:", bad, "|", "PASS" if ok else "FAIL", f"{time.monotonic() - t0:.0f} s")
sys.exit(0 if ok else 1)
