#!/usr/bin/env python3
"""A sampled reply beside a job that writes (a compaction's memory): how fast are both? (NM126)
joint_speed.py SERVER IDS_FILE SETTINGS [ROUNDS] [REPLIES]    SETTINGS "A=1,A=2 B=3": each a start of its own, taken in turn (A B B A ..); environment as for giveup.sh; JOBCOPY=N: the job's prompt has a text of N tokens twice and its beginning once more, so that it copies (NM154)"""
import glob, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids, sets = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())], sys.argv[3].split(","); R, K = [int(x) for x in sys.argv[4:]] + [2, 4][len(sys.argv) - 4:]
M = os.environ["MODELS"]; FG, BG = int(os.environ.get("FG", 12000)), int(os.environ.get("BG", 12000)); res = {s: [] for s in sets}; JC = int(os.environ.get("JOBCOPY", 0))
KEYS = "temperature=1.0 top_k=64 top_p=1.0 min_p=0.005"
def run(s):
    U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush(); Q, J = queue.Queue(), queue.Queue(); err = tempfile.TemporaryFile("w+")
    env = dict(os.environ, WM_NEMO_USES=U.name, **dict(x.split("=") for x in s.split()))
    p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "65536", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env, bufsize=1)
    def rd():
        for l in p.stdout: w = l.split(); w and (J if w[0][0] == "J" else Q).put((time.time(), w))
        Q.put((0, ["ERR", "gone"])); J.put((0, ["JERR", "gone"]))
    threading.Thread(target=rd, daemon=True).start()
    def send(x): p.stdin.write(x + "\n"); p.stdin.flush()
    while Q.get(timeout=300)[1][0] != "READY": pass
    def gen(x, n, seed):
        send("GEN %d %s seed=%d %s" % (n, KEYS, seed, ",".join(map(str, x)))); o, at = [], []
        while True:
            z, w = Q.get(timeout=200)
            if w[0] == "T": o.append(int(w[1])); at.append(z)
            elif w[0] == "ERR": err.seek(0); raise SystemExit(" ".join(w) + "\n" + err.read()[-2000:])
            elif w[0] == "DONE": return o, at, w
    half = len(ids) // 2; cur = ids[:FG]; cur = cur + gen(cur, 200, 1)[0]; v = []
    for i in range(K):
        a = half + 3000 * i; send("JOB j%d gen 6000 %s seed=%d %s" % (i, KEYS, 50 + i, ",".join(map(str, ids[a:a + BG] if not JC else ids[a:a + JC] * 2 + ids[a:a + JC // 8])))); n = 0
        # it reads while nothing else runs, then writes
        while n < 100:
            w = J.get(timeout=120)[1]
            if w[0] in ("JERR", "JDONE"): break
            n += w[0] == "JT"
        P = cur + ids[FG + 90 * i:][:90]; o, at, d = gen(P, 400, 100 + i); cur = P + o; send("JSTOP j%d" % i); b = []
        while True:
            z, w = J.get(timeout=60)
            if w[0] == "JT": b.append(z)
            if w[0] in ("JDONE", "JERR"): break
        # behind the first 40 tokens: the first windows of a kind capture their graphs
        if len(at) > 150: t0, t1 = at[40], at[-1]; v.append(((len(at) - 41) / (t1 - t0), sum(t0 < z <= t1 for z in b) / (t1 - t0), at[0]))
    send("QUIT"); p.wait(30); res[s] += v; print("%-36s reply %s t/s, job %s t/s" % (s, " ".join("%.0f" % x[0] for x in v), " ".join("%.0f" % x[1] for x in v)), flush=True)
for i in range(R): [run(s) for s in (sets if i % 2 == 0 else sets[::-1])]
for s, v in res.items(): print("== %-33s mean of %d: reply %.1f t/s, job %.1f t/s" % (s, len(v), *(sum(x[k] for x in v) / max(1, len(v)) for k in range(2))))
