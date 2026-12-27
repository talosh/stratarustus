#!/usr/bin/env python3
"""How long does a request wait when the conversation before it is set aside in RAM, or comes back from there? A long conversation and an unrelated one in turn.
aside.py SERVER IDS_FILE [ROUNDS] [SETTINGS "A=1,A=2 B=3"]    LONG=tokens of the long one; environment as for giveup.sh"""
import glob, os, queue, re, subprocess, sys, tempfile, threading, time
exe, ids = sys.argv[1], [int(x) for x in re.findall(r"\d+", open(sys.argv[2]).read())]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 5; sets = sys.argv[4].split(",") if len(sys.argv) > 4 else ["X=1"]
M, LONG = os.environ["MODELS"], int(os.environ.get("LONG", 26000)); mid = lambda v: sorted(v)[len(v) // 2] if v else 0
for s in sets:
    U = tempfile.NamedTemporaryFile(); U.write(open(os.environ["WM_NEMO_USES"], "rb").read()); U.flush(); Q = queue.Queue(); err = tempfile.TemporaryFile("w+")
    p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "65536", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=dict(os.environ, WM_NEMO_USES=U.name, WM_NEMO_TELL="1", **dict(x.split("=") for x in s.split())))
    def rd(p=p, Q=Q):
        for l in p.stdout: w = l.split(); w and Q.put((time.time(), w))
        Q.put((0, ["ERR", "gone"]))
    threading.Thread(target=rd, daemon=True).start()
    while Q.get(timeout=300)[1][0] != "READY": pass
    def gen(x, n=8):
        t = time.time(); p.stdin.write("GEN %d temperature=0 %s\n" % (n, ",".join(map(str, x)))); p.stdin.flush(); o, first = [], 0
        while True:
            z, w = Q.get(timeout=100)
            if w[0] == "T": first = first or z - t; o.append(int(w[1]))
            elif w[0] == "ERR": err.seek(0); raise SystemExit(" ".join(w) + err.read()[-1500:])
            elif w[0] == "DONE": return o, 1e3 * first
    a = [2, 3] + ids[:LONG] + [4]; b = [2, 3] + ids[60000:69000] + [4]; a = a + gen(a)[0]; b = b + gen(b)[0]; r = {0: [], 1: []}
    for i in range(K):
        for k in 0, 1:
            x = (a, b)[k] + [2, 3] + ids[80000 + 200 * i + 100 * k:][:20] + [4]; o, first = gen(x); r[k].append(first)
            if k: b = x + o
            else: a = x + o
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(30); err.seek(0); e = err.read()
    ms = lambda v: [float(a) * {"ms": 1, "s": 1e3, "µs": 1e-3}[u] for a, u in v]
    out = ms(re.findall(r"to RAM in ([\d.]+)(ms|µs|s)", e)); back = ms(re.findall(r"back from RAM: .*all after ([\d.]+)(ms|µs|s)", e))
    print("%-20s back to %d tokens: first token after %.0f ms (%s), to the other's 9,000: %.0f (%s); to RAM %s ms, back %s ms" % (s, LONG, mid(r[0]), " ".join("%.0f" % x for x in r[0]), mid(r[1]), " ".join("%.0f" % x for x in r[1]), " ".join("%.0f" % x for x in out), " ".join("%.0f" % x for x in back)), flush=True)
