#!/usr/bin/env python3
"""R5K-3: the crash of 2026-12-23 23:38: a prompt read into a card that idle conversations and the promoted KV have filled.

    oom_p5k.py <strata-wm> <out.json> [KEY=VALUE ...]        ($FX fixtures, $MD model directory; the engine's env from $CFG, production's config)

Two conversations are parked and a prepared (compacted) one waits, then a new conversation of growing size is read, answered, and read on
from a checkpoint (the server's read ahead). Its size decides how much the promoted KV leaves free, so several are tried. PASS: the engine
answers all of them; the greedy replies are kept in the file, to compare engines."""
import json, os, subprocess, sys, time

FX, MD = os.environ["FX"], os.environ["MD"]
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().replace("\n", ",").split(",") if x.strip()]
big = toks("mix-64k.tokens") + toks("mix-32k.tokens") + toks("src/src-8k.tokens")
IM, NL = 248045, 198


def conv(at, n):                                                                       # turns of 2,000 tokens, as a chat: checkpoints need turn headers
    out = []
    while len(out) < n:
        out += [IM, 200 + 100 * (len(out) // 2000 % 2), NL] + (big + big)[at + len(out):at + len(out) + 1997]
    return out[:n]


exe, out = sys.argv[1:3]
env = {**os.environ, **{k: str(v) for k, v in json.load(open(os.environ["CFG"]))["env"].items()}, "WM_MEM_LOG": "1", **dict(a.split("=", 1) for a in sys.argv[3:])}
log = out + ".log"
p = subprocess.Popen([exe, "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, bufsize=1, env=env)
R, t0 = [], time.monotonic()


def until(first, what):
    ids = []
    for line in p.stdout:
        w = line.split()
        if w and w[0] == "T":
            ids.append(int(w[1]))
        if w and w[0] in ("ERR", "JERR", first):
            free = [16384 - int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()]
            R.append({"what": what, "ok": w[0] == first, "line": line.strip()[:160], "ids": ids, "free": free, "t": round(time.monotonic() - t0, 1)})
            print({k: v for k, v in R[-1].items() if k != "ids"}, flush=True)
            return w[0] == first
    R.append({"what": what, "ok": False, "line": "ENGINE GONE", "ids": ids})
    print(R[-1]["what"], "ENGINE GONE", flush=True)
    return False


def say(line, first, what):
    try:
        p.stdin.write(line + "\n"), p.stdin.flush()
    except BrokenPipeError:
        pass
    return until(first, what)


j = lambda x: ",".join(map(str, x))
until("READY", "ready")
say(f"GEN 60 {j(conv(0, 91320))}", "DONE", "main 91K")
say(f"GEN 60 {j(conv(40000, 34064))}", "DONE", "side 34K (main parked)")
say(f"JOB p prefill {j(conv(20000, 50373))}", "JDONE", "prepared 50K")
for i, n in enumerate(int(x) for x in os.environ.get("SIZES", "57227,61300,65400,69500").split(",")):
    c = conv(3000 + 500 * i, n)
    if not say(f"GEN 100 {j(c)}", "DONE", f"new {n}") and p.poll() is not None:
        break
    k = (n - 6500) // 2000 * 2000 + 3                                                     # the next prompt leaves this one there: a checkpoint, then ~7K to read
    if not say(f"GEN 0 {j(c[:k] + big[70000 + i * 100:70000 + i * 100 + n - k + 62])}", "DONE", f"read ahead {n}") and p.poll() is not None:
        break
try:
    p.stdin.write("QUIT\n"), p.stdin.flush(), p.wait(timeout=60)
except Exception:  # noqa: BLE001
    p.kill()
ok = all(r["ok"] for r in R) and p.returncode == 0
json.dump({"ok": ok, "rc": p.returncode, "steps": R}, open(out, "w"))
print("rc", p.returncode, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
