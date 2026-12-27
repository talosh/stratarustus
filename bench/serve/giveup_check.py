#!/usr/bin/env python3
"""Does a background piece that is given up spoil what the chat reads next? (UR5K-40)

giveup_check.py EXE IDS_FILE [ADDITIONS]     both cards, nothing else on them; IDS_FILE: at least 60,000 token ids of real text, separated by commas, spaces or lines
  MODELS=DIR   the model's folder             WM_*   as in service (WM_BG_CHUNK=4096 WM_BG_WIN_ROWS=0 WM_NVLINK=0 by default)

A conversation of 30,000 tokens grows by 70 to 1,300 tokens at a time, as in service: only the addition is read, and nothing is copied ahead for so few rows. Before each one a
background job reads, and the request interrupts one of its pieces. Then the same prompts twice without a job. The probabilities of the token behind each addition must agree with
those as well as these two do with each other. Last line: CLEAN, WRONG or CRASH. Engine 88605cb55c57 (NM96 to NM115) crashes at the first addition."""
import glob, json, math, os, queue, random, re, subprocess, sys, tempfile, threading, time
exe, ids = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 24; T0 = time.time()
M = os.environ.get("MODELS", "/mnt/ssd_cache/nemochonk"); assert len(ids) >= 60000, "%d ids, 60,000 are needed" % len(ids)
def log(*a): print("%6.1f" % (time.time() - T0), *a, flush=True)
env = dict(os.environ); [env.setdefault(k, v) for k, v in dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", WM_NVLINK="0", WM_BG_CHUNK="4096", WM_BG_WIN_ROWS="0").items()]
err = tempfile.NamedTemporaryFile("w+", suffix=".err", delete=False)
p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "196608", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
Q = queue.Queue(); J = {}
def reader():
    for l in p.stdout:
        w = l.split()
        if w and w[0] in ("JACK", "JP", "JT", "JDONE", "JERR"): J.setdefault(w[1], []).append(w)
        elif w: Q.put(w)
    Q.put(["ERR", "engine", "gone"])
threading.Thread(target=reader, daemon=True).start()
class Gone(Exception): pass
def send(s):
    try: p.stdin.write(s + "\n"); p.stdin.flush()
    except OSError: raise Gone("engine gone")
def gen(ids, n=3):
    """n greedy tokens behind `ids`, their likely tokens, how many tokens were read"""
    send("GEN %d logprobs=10 %s" % (n, ",".join(map(str, ids)))); o, lp, had = [], [], 0
    while True:
        w = Q.get(timeout=180)
        if w[0] == "T": o.append(int(w[1]))
        elif w[0] == "LP": lp.append({int(x.split(":")[0]): float(x.split(":")[1]) for x in w[2:]})
        elif w[0] == "RESUME": had = int(w[1])
        elif w[0] == "ERR": raise Gone(" ".join(w)[:200])
        elif w[0] == "DONE": return o, lp, len(ids) - had
def apart(a, b):
    x, y = a[1][0], b[1][0]; c = set(x) & set(y)
    return sum(abs(math.exp(x[k]) - math.exp(y[k])) for k in c) / max(1, len(c)) + (1 - len(c) / max(len(x), 1)) * .05
verdict = "CRASH"
try:
    while True:
        w = Q.get(timeout=400)
        if w[0] == "READY": break
        if w[0] == "ERR": raise Gone(" ".join(w)[:200])
    cut = len(ids) * 2 // 3; V, X = ids[:cut], ids[cut:]; r = random.Random(4); size = min(20000, len(X) - 1)
    N = ([157, 90, 300, 150, 700, 80, 128, 200, 1300, 148, 400, 70] * (1 + K // 12))[:K]; Y = [(lambda a: V[a:a + n])(r.randrange(31000, len(V) - 1300)) for n in N]
    cur = V[:30000]; cur = cur + gen(cur, 2)[0]; log("conversation read"); send("JSHARE 0.45"); got, P = [], []
    for i, y in enumerate(Y):
        n = "b%d" % i; a = r.randrange(0, len(X) - size); send("JOB %s prefill %s" % (n, ",".join(map(str, X[a:a + size])))); time.sleep(r.uniform(.9, 2.6))
        P.append(cur + y); g = gen(P[-1]); got.append(g); cur = P[-1] + g[0]; send("JSTOP " + n); t = time.time()
        while time.time() - t < 4 and not any(x[0] in ("JDONE", "JERR") for x in J.get(n, [])): time.sleep(.02)
    log("%d additions read behind interrupted pieces, no crash" % len(got)); time.sleep(.3)
    one = [gen(x) for x in P]; two = [gen(x) for x in P]; A = [apart(a, b) for a, b in zip(got, one)]; B = [apart(a, b) for a, b in zip(one, two)]; most = max(.02, 4 * max(B))
    for n, a, b, g in zip(N, A, B, got): log("%5d tokens (%d read): %.4f apart with an interruption, %.4f without%s" % (n, g[2], a, b, "   <--" if a > most else ""))
    log("mean %.4f with, %.4f without" % (sum(A) / K, sum(B) / K)); verdict = "WRONG" if any(a > most for a in A) else "CLEAN"
except Gone as x: log("engine:", x)
finally:
    try: send("QUIT"); p.wait(10)
    except Exception: p.kill()
    log("its last words:", open(err.name).read().strip().split("\n")[-1][:160], "(%s)" % err.name); print(verdict, flush=True)
