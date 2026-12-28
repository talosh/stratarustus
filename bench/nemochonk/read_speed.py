#!/usr/bin/env python3
"""A sampled reply beside a job that reads (a compaction): how fast is the reply, how long does it stand still, when is the job through? (NM127)
read_speed.py SERVER IDS_FILE SETTINGS [ROUNDS] [REPLIES]    SETTINGS "A=1,A=2 B=3": each a start of its own, taken in turn (A B B A ..); environment as for giveup.sh; CTX, FG, BG: context, tokens of the reply's conversation and of the job's; ERR=FILE keeps what the last engine said (WM_BG_TRACE=1: each slice)"""
import glob, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids, sets = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())], sys.argv[3].split(","); R, K = [int(x) for x in sys.argv[4:]] + [2, 4][len(sys.argv) - 4:]
M = os.environ["MODELS"]; FG, BG = int(os.environ.get("FG", 12000)), int(os.environ.get("BG", 40000)); res = {s: [] for s in sets}
COPY = int(os.environ.get("COPY", 0))  # the reply goes on with a text of so many tokens that the prompt has twice: windows of 16 rows
KEYS = "temperature=0" if COPY else "temperature=1.0 top_k=64 top_p=1.0 min_p=0.005"
def run(s):
    U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush(); Q, J = queue.Queue(), queue.Queue(); err = open(os.environ["ERR"], "w+") if "ERR" in os.environ else tempfile.TemporaryFile("w+")
    env = dict(os.environ, WM_NEMO_USES=U.name, **dict(x.split("=") for x in s.split()))
    p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", os.environ.get("CTX", "65536"), "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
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
    half = len(ids) // 2; cur = ids[:FG] if not COPY else ids[:COPY] * 2 + ids[:COPY // 8]; cur = cur + gen(cur, 200, 1)[0]; v = []; N = int(os.environ.get("REPLY", 500))
    for i in range(K):
        a = half + 3000 * i; t = time.time(); send("JOB j%d prefill %s" % (i, ",".join(map(str, (ids * 2)[a:a + BG])))); time.sleep(float(os.environ.get("AFTER", 1)))
        P = cur + ids[FG + 90 * i:][:90] if not COPY else ids[:COPY] * 2 + ids[:COPY // 8 * (i % 7 + 1) + 20 * i]; g = time.time(); o, at, d = gen(P, N, 100 + i); cur = P + o; fed = 0
        while True:
            z, w = J.get(timeout=120)
            if w[0] == "JP" and z <= at[-1]: fed = int(w[2])
            if w[0] in ("JDONE", "JERR"): break
        if w[0] == "JERR": err.seek(0); raise SystemExit(" ".join(w) + "\n" + err.read()[-2000:])
        gaps = sorted(y - x for x, y in zip(at, at[1:]))
        if len(at) > 150: v.append((len(at) / (at[-1] - at[0]), 1e3 * gaps[-1], at[0] - g, z - t, fed / (at[-1] - t), 1e3 * (at[-1] - at[0]) / max(1, len(at) - 1 - int(d[6]))))
    send("QUIT"); p.wait(30); res[s] += v; print("%-44s reply t/s, longest gap ms, first token s, job done s, read t/s meanwhile, ms a window with all pauses: %s" % (s, " | ".join("%.0f %.0f %.2f %.1f %.0f %.2f" % x for x in v)), flush=True)
for i in range(R): [run(s) for s in (sets if i % 2 == 0 else sets[::-1])]
for s, v in res.items(): print("== %-41s mean of %d: reply %.1f t/s, longest gap %.0f ms, first token %.2f s, job done after %.1f s, read meanwhile %.0f t/s, %.2f ms a window with all pauses" % (s, len(v), *(sum(x[k] for x in v) / max(1, len(v)) for k in range(6))))
