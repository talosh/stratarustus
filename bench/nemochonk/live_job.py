#!/usr/bin/env python3
"""What a compaction costs the replies beside it: its question read as records, or asked behind the conversation the engine holds (NM153).
live_job.py SERVER IDS_FILE [ORDER]    ORDER: n = no job, r = records (RECORDS tokens, nothing in common), l = live (the conversation and ASK tokens); environment as for read_speed.py
Each turn: REPLIES sampled replies of REPLY tokens, 90 new tokens before each, behind a conversation of FG tokens; the job starts with the first one (EARLY=1: half a second before it)"""
import glob, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids, order = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())], (sys.argv[3:] + ["nrllrn"])[0]
E = lambda k, d: int(os.environ.get(k, d)); FG, REC, ASK, WRITE, N, REPLY = E("FG", 100000), E("RECORDS", 45000), E("ASK", 3000), E("WRITE", 1500), E("REPLIES", 6), E("REPLY", 500)
M = os.environ["MODELS"]; Q, J = queue.Queue(), queue.Queue(); err = open(os.environ.get("ERR", "/nvme/strata-nemochonk/logs/live_job.err"), "w+")
U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush()
p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", os.environ.get("CTX", "196608"), "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=dict(os.environ, WM_NEMO_USES=U.name), bufsize=1)
def rd():
    for l in p.stdout: w = l.split(); w and (J if w[0][0] == "J" else Q).put((time.time(), w))
    Q.put((0, ["ERR", "gone"])); J.put((0, ["JERR", "gone"]))
threading.Thread(target=rd, daemon=True).start()
def die(w): err.seek(0); p.kill(); raise SystemExit(" ".join(w) + "\n" + err.read()[-2500:])
def send(x): p.stdin.write(x + "\n"); p.stdin.flush()
while Q.get(timeout=300)[1][0] != "READY": pass
K = "temperature=1.0 top_k=64 top_p=1.0 min_p=0.005"
ask = lambda a: [3] + [x for x in ids[a:a + 88] if x > 20] + [4]
def gen(x, n, seed):
    send("GEN %d %s seed=%d %s" % (n, K, seed, ",".join(map(str, x)))); o, at = [], []
    while True:
        z, w = Q.get(timeout=300)
        if w[0] == "T": o.append(int(w[1])); at.append(z)
        elif w[0] == "ERR": die(w)
        elif w[0] == "DONE": return o, at
base = [x for x in ids[:FG] if x > 20]; t = time.time(); gen(base, 64, 1); print("conversation of %d tokens there after %.1f s" % (FG, time.time() - t), flush=True)
R = {}
for i, kind in enumerate(order):
    cur = base; made = 0; spent = 0; first = 0; t = time.time(); job = None
    # back to the conversation first, with room for a checkpoint at its end: every turn starts the same
    gen(base + ask(FG), 8, 2); t = time.time()
    if kind != "n":
        text = ids[FG + 5000:] + ids[1000:]; text = text[7 * i:][:REC] if kind == "r" else base + ask(FG) + ids[FG + 2000 + 7 * i:][:ASK]
        send("JOB j%d gen %d %s seed=%d %s" % (i, WRITE, K, i, ",".join(map(str, text)))); time.sleep(0.5 if E("EARLY", 0) else 0)
    for k in range(N):
        o, at = gen(cur + ask(FG + 90 * k), REPLY, 10 + k); cur = cur + ask(FG + 90 * k) + o; made += len(o)
        if len(o) > 9: spent += at[-1] - at[0]
    wall = time.time() - t; job = "";
    if kind != "n":
        held = asked = 0; read = None
        while True:
            z, w = J.get(timeout=300)
            if w[0] == "JACK": held, asked = int(w[3]), int(w[4])
            if w[0] == "JT" and read is None: read = z - t
            if w[0] == "JERR": die(w)
            if w[0] == "JDONE": break
        job = "; job: %d of %d tokens held, first word after %.1f s, done after %.1f s, %s written" % (held, asked, read or 0, z - t, w[2])
    R.setdefault(kind, []).append((wall / made * 1e3, wall, made)); print("%s: %d tokens in %.1f s, %.2f ms a token with all waits, %.0f t/s while writing%s" % (kind, made, wall, wall / made * 1e3, made / spent, job), flush=True)
send("QUIT"); p.wait(60)
if "n" in R:
    alone = sum(x[0] for x in R["n"]) / len(R["n"])
    for k, v in R.items(): print("== %s: %.2f ms a token; a job costs the replies %s s" % (k, sum(x[0] for x in v) / len(v), " and ".join("%.1f" % (x[1] - x[2] * alone / 1e3) for x in v)))
