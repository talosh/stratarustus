#!/usr/bin/env python3
"""How soon does an answer begin, alone and while a compaction reads? A conversation grows by 90 tokens at a time (ADD); in turn without and with a job behind it.
reaction.py SERVER IDS_FILE [PAIRS] [SETTINGS "A=1,A=2 B=3"]    environment as for giveup.sh; ERR=FILE keeps what the engine said (WM_NEMO_TELL=1: how each prompt was read)"""
import glob, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 8; sets = sys.argv[4].split(",") if len(sys.argv) > 4 else ["X=1"]
M, ADD = os.environ["MODELS"], int(os.environ.get("ADD", 90)); mid = lambda v: sorted(v)[len(v) // 2]
for s in sets:
    U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush(); Q, J = queue.Queue(), queue.Queue(); err = open(os.environ["ERR"], "w+") if "ERR" in os.environ else tempfile.TemporaryFile("w+")
    p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "65536", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=dict(os.environ, WM_NEMO_USES=U.name, **dict(x.split("=") for x in s.split())))
    def rd(p=p, Q=Q, J=J):
        for l in p.stdout: w = l.split(); w and (J if w[0][0] == "J" else Q).put((time.time(), w))
        Q.put((0, ["ERR", "gone"])); J.put((0, ["JERR", "gone"]))
    threading.Thread(target=rd, daemon=True).start()
    def send(x): p.stdin.write(x + "\n"); p.stdin.flush()
    while Q.get(timeout=300)[1][0] != "READY": pass
    def gen(x, n):
        t = time.time(); send("GEN %d temperature=0 %s" % (n, ",".join(map(str, x)))); o, first = [], 0
        while True:
            z, w = Q.get(timeout=100)
            if w[0] == "T": first = first or z - t; o.append(int(w[1]))
            elif w[0] == "ERR": err.seek(0); raise SystemExit(" ".join(w) + err.read()[-1500:])
            elif w[0] == "DONE": return o, 1e3 * first, float(w[3])
    cur = ids[:12000]; cur = cur + gen(cur, 60)[0]; r = {0: [], 1: []}
    for i in range(2 * K):
        job = i % 2
        if job: send("JOB j%d prefill %s" % (i, ",".join(map(str, ids[60000 + 1500 * i:][:30000])))); time.sleep(.8 + .037 * i)
        cur = cur + ids[14000 + ADD * i:][:ADD]; o, first, read = gen(cur, 60); cur = cur + o; r[job].append((first, read))
        if job:
            send("JSTOP j%d" % i)
            while J.get(timeout=30)[1][0] not in ("JDONE", "JERR"): pass
        time.sleep(.3)
    send("QUIT"); p.wait(30)
    print("%-28s first token after (median, all): alone %.0f ms (%s), prompt read in %.0f; while a job reads %.0f ms (%s), prompt read in %.0f" % (s, *(y for j in (0, 1) for y in (mid([x[0] for x in r[j]]), " ".join("%.0f" % x[0] for x in r[j]), mid([x[1] for x in r[j]])))), flush=True)
