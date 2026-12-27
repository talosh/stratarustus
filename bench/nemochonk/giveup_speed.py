#!/usr/bin/env python3
"""How fast is a reply right behind a background piece that was given up? (NM124)
giveup_speed.py SERVER IDS_FILE SETTINGS [ROUNDS] [REPLIES] [PIECE]    SETTINGS "A=1,A=2": each a start of its own, taken in turn (A B B A ..)
A conversation of 30,000 tokens; before each addition of 90 tokens a job reads another text, and the request interrupts one of its pieces of PIECE tokens. Greedy replies of 160 tokens."""
import glob, os, queue, random, re, subprocess, sys, tempfile, threading, time
exe, ids, sets = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())], sys.argv[3].split(","); R, K, PIECE = [int(x) for x in sys.argv[4:]] + [2, 12, 4096][len(sys.argv) - 4:]
M = os.environ["MODELS"]; res = {s: [] for s in sets}; H = float(os.environ.get("HALF", ".6"))  # seconds into a piece: about half its blocks
def run(s):
    U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush()
    env = dict(os.environ, WM_BG_CHUNK=str(PIECE), WM_BG_CHUNK_IDLE=str(PIECE), WM_BG_CHUNK_FAR=str(PIECE), WM_NEMO_USES=U.name, **dict(x.split("=") for x in s.split())); err = open("/nvme/strata-nemochonk/logs/giveup_speed.err", "w+")
    p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "131072", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env); Q = queue.Queue(); J = queue.Queue()
    def rd():
        for l in p.stdout: w = l.split(); w and (J if w[0][0] == "J" else Q).put((time.time(), w))
        Q.put((0, ["ERR", "gone"]))
    threading.Thread(target=rd, daemon=True).start()
    def send(x): p.stdin.write(x + "\n"); p.stdin.flush()
    def gen(x, n):
        t = time.time(); send("GEN %d %s" % (n, ",".join(map(str, x)))); o = []; at = []
        while True:
            z, w = Q.get(timeout=200)
            if w[0] == "T": o.append(int(w[1])); at.append(z)
            elif w[0] == "ERR": raise SystemExit(" ".join(w))
            elif w[0] == "DONE": return o, at, t
    while Q.get(timeout=300)[1][0] != "READY": pass
    cut = len(ids) * 2 // 3; V, X = ids[:cut], ids[cut:]; r = random.Random(7); cur = V[:30000]; cur = cur + gen(cur, 64)[0]; v = []
    for i in range(K):
        # a piece that was given up halves the next one, one that was read doubles it
        for k in range(2): send("JOB s%d_%d prefill %s" % (i, k, ",".join(map(str, X[i:i + 9]))))
        time.sleep(.4); a = r.randrange(0, len(X) - PIECE - 1200); b = r.randrange(31000, len(V) - 100); send("JOB b%d prefill %s" % (i, ",".join(map(str, X[a:a + PIECE + 1])))); time.sleep(H * PIECE / 4096 + r.uniform(-.2, .3))
        P = cur + V[b:b + 90]; o, at, t = gen(P, 160); cur = P + o; send("JSTOP b%d" % i); len(at) > 60 and v.append((at[0] - t, 39 / (at[39] - at[0]), (len(at) - 1) / (at[-1] - at[0]))); time.sleep(.2)
    send("QUIT"); p.wait(20); err.seek(0); e = err.read(); g = [int(x) for x in re.findall(r"given up after (\d+) blocks", e)]; res[s] += v; m = lambda k: sorted(x[k] for x in v)[len(v) // 2]
    print("%-22s first token %.2f s, first 40 tokens %.1f t/s, all 160 %.1f t/s (medians of %d); given up after %s blocks" % (s, m(0), m(1), m(2), len(v), g), flush=True)
for i in range(R): [run(s) for s in (sets if i % 2 == 0 else sets[::-1])]
for s, v in res.items(): print("== %-19s mean of %d: first token %.3f s, first 40 tokens %.1f t/s, all 160 %.1f t/s" % (s, len(v), *(sum(x[k] for x in v) / len(v) for k in range(3))))
