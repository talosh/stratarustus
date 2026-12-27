#!/usr/bin/env python3
"""Is a conversation still what a fresh read of its text gives, after a job read and wrote beside its reply? (NM127)
afterjob.py SERVER IDS_FILE [CONVERSATIONS]    environment as for giveup.sh; WM_BG_LONG=0: the old way of reading"""
import glob, math, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 6
M = os.environ["MODELS"]; U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush(); Q, J = queue.Queue(), queue.Queue(); err = tempfile.TemporaryFile("w+")
p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "32768", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=dict(os.environ, WM_NEMO_USES=U.name), bufsize=1)
def rd():
    for l in p.stdout: w = l.split(); w and (J if w[0][0] == "J" else Q).put(w)
    Q.put(["ERR", "gone"]); J.put(["JERR", "gone"])
threading.Thread(target=rd, daemon=True).start()
def send(x): p.stdin.write(x + "\n"); p.stdin.flush()
while Q.get(timeout=400)[0] != "READY": pass
def gen(x, n, keys=""):
    send("GEN %d %s %s" % (n, keys, ",".join(map(str, x)))); o, lp, had = [], [], 0
    while True:
        w = Q.get(timeout=100)
        if w[0] == "T": o.append(int(w[1]))
        elif w[0] == "LP": lp.append({int(v.split(":")[0]): float(v.split(":")[1]) for v in w[2:]})
        elif w[0] == "RESUME": had = int(w[1])
        elif w[0] == "ERR": err.seek(0); raise SystemExit(" ".join(w) + err.read()[-1500:])
        elif w[0] == "DONE": return o, lp, had
def apart(a, b):
    """(mean difference of a likely token's probability while both replies are the same, places compared, the first place alone)"""
    n = next((i + 1 for i in range(min(len(a[0]), len(b[0]))) if a[0][i] != b[0][i]), min(len(a[0]), len(b[0]))); n = min(n, len(a[1]), len(b[1]))
    d = [[abs(math.exp(a[1][i][t]) - math.exp(b[1][i][t])) for t in set(a[1][i]) & set(b[1][i])] for i in range(n)]; f = [x for v in d for x in v]
    return sum(f) / len(f), n, sum(d[0]) / len(d[0])
rows = []; keys = "logprobs=10"
for k in range(K):
    A, B = ids[4100 * k:][:4000], ids[4100 * k + 50000:][:3000]; tail = ids[100000 + 50 * k:][:9]
    gen(A, 8); send("JOB j%d gen 150 %s" % (k, ",".join(map(str, B)))); r = gen(A, 300)[0]
    W = []
    while True:
        w = J.get(timeout=60)
        if w[0] == "JT": W.append(int(w[2]))
        if w[0] in ("JDONE", "JERR"): break
    x, y = A + r + tail, B + W + tail; a, b = gen(x, 24, keys), gen(y, 24, keys)
    def fresh():
        for z in range(4): gen(ids[60000 + 7000 * z + 100 * k:][:6000], 2)  # until nothing of it is kept
        f = gen(x, 24, keys), gen(y, 24, keys); assert f[0][2] == f[1][2] == 0; return f
    f = fresh(); c = [apart(a, f[0]), apart(b, f[1])]; rows.append(c); say = "%d kept %d of %d, %d of %d | after the job / fresh: %s" % (k, a[2], len(x), b[2], len(y), "  ".join("%.4f(%d) %.4f" % v for v in c))
    if max(c)[0] > .01:  # what do two fresh reads give for the same texts?
        g = fresh(); say += " | again: %s | fresh / fresh: %s" % ("  ".join("%.4f(%d) %.4f" % v for v in (apart(a, g[0]), apart(b, g[1]))), "  ".join("%.4f(%d) %.4f" % v for v in (apart(f[0], g[0]), apart(f[1], g[1]))))
    print(say, flush=True)
print("== %d conversations, mean: the reply's %.4f, the job's %.4f; largest %.4f" % (len(rows), *(sum(r[c][0] for r in rows) / len(rows) for c in range(2)), max(v[0] for r in rows for v in r)))
send("QUIT"); p.wait(30)
