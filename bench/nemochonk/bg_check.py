#!/usr/bin/env python3
# Background sessions of the NemoChonk engine through the serve protocol (NM46): jobs while idle and beside a reply, adoption, parking, slots given back.
# bg_check.py [CONTEXT]
import atexit, glob, math, os, queue, shutil, subprocess, sys, threading, time
R = "/nvme/strata-nemochonk"; M = R + "/models/unsloth-q8kxl"; CTX = sys.argv[1] if len(sys.argv) > 1 else "32768"
shutil.copyfile(R + "/runs/uses-frozen.f32", R + "/scratch/uses-bg.f32")
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2", WM_NVLINK="0", WM_NEMO_CARD_MIB="16384", WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts", WM_NEMO_USES=R + "/scratch/uses-bg.f32")
err = open(R + "/logs/bg_check.err", "w")
p = subprocess.Popen([os.environ.get("SERVE_BIN", R + "/target/release/strata-wm"), "--serve", "--no-embed", "--max-context", CTX, "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
Q = queue.Queue(); J = {}; jobs = threading.Condition()
def reader():
    for l in p.stdout:
        l = l.rstrip(); w = l.split()
        if w[0] in ("JACK", "JP", "JT", "JDONE", "JERR"):
            with jobs: J.setdefault(w[1], []).append((time.time(), w)); jobs.notify_all()
        else: Q.put(l)
    Q.put("ERR engine gone"); 
    with jobs: J["gone"] = 1; jobs.notify_all()
threading.Thread(target=reader, daemon=True).start()
def line(t=100): return Q.get(timeout=t)
# whatever happens, no engine stays behind: the next check would find the cards full
atexit.register(lambda: p.poll() is None and p.kill())
# behind another model the kept experts come out of swap first, and locking them took 433 s once
while not line(900).startswith("READY"): pass
def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
bad = 0
def check(what, ok):
    global bad
    print("  ok  " if ok else "  BAD ", what, flush=True); bad += not ok
def gen(name, ids, n, keys="", say=True):
    send("GEN %d %s %s" % (n, keys, ",".join(map(str, ids)))); out, lp, resume, at = [], [], 0, []
    while True:
        w = line().split()
        if w[0] == "T": out.append(int(w[1])); at.append(time.time())
        elif w[0] == "LP": lp.append({int(x.split(":")[0]): float(x.split(":")[1]) for x in w[2:]})
        elif w[0] == "RESUME": resume = int(w[1])
        elif w[0] == "ERR": print(name, w); return out, lp, resume, 0, 0
        elif w[0] == "DONE":
            tps = (int(w[1]) - 1) / max(float(w[4]), 1) * 1e3; gap = max([b - a for a, b in zip(at, at[1:])] or [0])
            if say: print(f"{name:44} {w[1]} tokens, prompt {w[2]} from {resume} in {float(w[3]):.0f} ms, reply {tps:.1f} t/s, drafts {w[6]}/{w[7]}, longest gap {gap * 1e3:.0f} ms", flush=True)
            return out, lp, resume, float(w[4]) / max(int(w[1]) - 1 - int(w[6]), 1), tps  # ms a window: what a reply says decides how many drafts are taken
def done(j, limit=60):
    end = time.time() + limit
    with jobs:
        while not any(w[0] in ("JDONE", "JERR") for _, w in J.get(j, [])):
            if "gone" in J or not jobs.wait(end - time.time()): print("job", j, "did not end"); return None
        e = J[j]; w = e[-1][1]
        print(f"job {j:40} {' '.join(w[2:])}; {len([1 for x in e if x[1][0] == 'JP'])} pieces, {e[-1][0] - e[0][0]:.2f} s", flush=True)
        return [int(x[1][2]) for x in e if x[1][0] == "JT"] if w[0] == "JDONE" else None
def stat(): send("JSTAT"); l = line(); print("       ", l[:230]); return l
P = [list(map(int, l.split()[1].split(","))) for l in open(R + "/runs/prompts.ids")][:4]
ids = lambda f: [int(x) for x in open(R + "/runs/" + f).read().replace("\n", ",").replace(" ", ",").split(",") if x]
LONG, LB = ids("read4096a.ids")[:4000], ids("read4096b.ids")[:4000]
def apart(a, b):  # mean difference of a probability while both replies are the same; two fresh reads: 0.004-0.005 (one pair's largest is 0.05-0.17)
    v = [abs(math.exp(a[1][i][t]) - math.exp(b[1][i][t])) for i in range(min(len(a[1]), len(b[1]))) if a[0][:i] == b[0][:i] for t in set(a[1][i]) & set(b[1][i])]
    return sum(v) / len(v)
def places(a, b): return [sum(abs(math.exp(a[1][i][t]) - math.exp(b[1][i][t])) for t in set(a[1][i]) & set(b[1][i])) / max(1, len(set(a[1][i]) & set(b[1][i]))) for i in range(min(len(a[1]), len(b[1]))) if a[0][:i] == b[0][:i]]
A = gen("a conversation", [1, 3] + LONG + [4], 200); gen("again", [1, 3] + LONG + [4], 400); s0 = stat()
send("JOB sum gen 96 " + ",".join(map(str, P[0]))); G = done("sum"); check("a summary was written behind an idle conversation", bool(G) and len(G) == 96)
F = gen("the conversation goes on", [1, 3] + LONG + [4] + A[0] + [2, 3] + P[1][-20:-1] + [4], 32); check("nothing of it was lost", F[2] >= 4000)
N = [1, 3] + LB + [4]; more = N + P[2][-9:]
send("JOB new prefill " + ",".join(map(str, N))); done("new"); stat()
C = gen("on the new one: adopted", more, 24, "logprobs=10"); check(f"read in the background ({C[2]} of {len(more)})", C[2] >= len(N) - 1); stat()
gen("(another)", P[3], 8, say=False); X = gen("the same, read afresh", more, 24, "logprobs=10"); gen("(another)", P[3], 8, say=False); Y = gen("and again", more, 24, "logprobs=10")
print(f"        probabilities apart: adopted / fresh {apart(C, X):.4f} {apart(C, Y):.4f}, fresh / fresh {apart(X, Y):.4f}"); check("adopted = fresh within the noise", min(apart(C, X), apart(C, Y)) < 0.01)
same = gen("the same, alone", more, 400)
send("JOB beside prefill " + ",".join(map(str, [1, 3] + LONG[1000:] + [4]))); T = gen("beside a job that reads", more, 400); stat(); done("beside")
send("JOB beside2 gen 200 " + ",".join(map(str, P[0]))); T2 = gen("beside a job that writes", more, 400); done("beside2")
check(f"a reply's windows take at most twice as long beside a job ({T[3]:.1f}, {T2[3]:.1f} ms against {same[3]:.1f})", max(T[3], T2[3]) < 2 * same[3])
# NM126: a job that writes shares the reply's windows; afterwards both conversations hold what a fresh read of their texts gives
N2 = [1, 3] + LB[500:3500] + [4]; send("JOB both gen 200 " + ",".join(map(str, N2))); T3 = gen("beside a job that reads, then writes", more, 400); W = done("both") or []; s = stat()
check("they shared windows", os.environ.get("WM_BG_JOINT") == "0" or int(s.split("joint=")[1].split()[0]) > 20)
tail = P[2][-9:]; e1 = gen("the reply's conversation goes on", more + T3[0] + tail, 24, "logprobs=10"); e2 = gen("on what the job wrote: adopted", N2 + W + tail, 24, "logprobs=10")
check(f"nothing was read again ({e1[2]} of {len(more + T3[0] + tail)}, {e2[2]} of {len(N2 + W + tail)})", e1[2] >= len(more) + 390 and e2[2] >= len(N2) + 190)
for x in (LONG + LB + LONG[:900], LB + LONG + LB[:900], LONG[500:] + LB + LONG[:900], P[3]): gen("(another)", [1, 3] + x + [4], 8, say=False)
e3 = gen("the first, read afresh", more + T3[0] + tail, 24, "logprobs=10"); e4 = gen("the second, read afresh", N2 + W + tail, 24, "logprobs=10")
for x in (LONG + LB + LONG[:900], LB + LONG + LB[:900], LONG[500:] + LB + LONG[:900], P[3]): gen("(another)", [1, 3] + x + [4], 8, say=False)
e5 = gen("the first, read afresh again", more + T3[0] + tail, 24, "logprobs=10")
print("        places compared, by place:", *("; ".join("%s %d: %s" % (n, len(v), " ".join("%.3f" % x for x in v)) for n, v in (("after / fresh", places(e1, e3)), ("after / again", places(e1, e5)), ("fresh / again", places(e3, e5)))),))
print(f"        probabilities apart: {apart(e1, e3):.4f} and {apart(e2, e4):.4f}; the first again {apart(e1, e5):.4f}, its fresh ones {apart(e3, e5):.4f}"); check("both as if read afresh", e3[2] < 500 and e4[2] < 500 and max(apart(e1, e3), apart(e2, e4)) < 0.02)
big = [1, 3] + LONG + LB + LONG[:2000] + [4]; b1 = gen("10K conversation", big, 32); gen("an unrelated one: the first is parked", P[1], 64); stat()
b2 = gen("back to the first", big + b1[0] + [2, 3] + P[1][-20:-1] + [4], 32); check(f"it came back from RAM ({b2[2]} of {len(big)})", b2[2] >= len(big)); stat()
# NM94: a job reads one long piece, which a request makes it drop; then it goes on, and what it read is good
deep = [1, 3] + ids("deep131072.ids")[:min(26000, int(CTX) - 2000)] + [4]; time.sleep(5.5)
send("JOB long prefill " + ",".join(map(str, deep))); time.sleep(2.0); t0 = time.time(); w = gen("asked while a job reads a long piece", P[1], 16); wait = time.time() - t0
check(f"the request waited for no whole piece ({wait:.2f} s in all)", wait < 2.0); done("long", 90)
v = gen("on what the job read: adopted", deep + P[2][-9:], 24, "logprobs=10"); check(f"all of it was read ({v[2]} of {len(deep) + 9})", v[2] >= len(deep) - 1)
for x in (LONG + LB + LONG[:900], LB + LONG + LB[:900], LONG[500:] + LB + LONG[:900], P[3]): gen("(another)", [1, 3] + x + [4], 8, say=False)  # so many long ones that it is not parked any more
u = gen("the same, read afresh", deep + P[2][-9:], 24, "logprobs=10"); check("it was read afresh", u[2] == 0); print(f"        probabilities apart: {apart(v, u):.4f}"); check("a job that was interrupted read the same", apart(v, u) < 0.02)
z = gen("alone again", more, 400); check(f"back to full speed (windows of {z[3]:.1f} ms against {same[3]:.1f}, {z[4]:.0f} t/s against {same[4]:.0f})", z[3] < 1.3 * same[3] or z[4] > same[4])  # other texts have moved the experts meanwhile
send("QUIT"); check("clean end", p.wait(30) == 0)
print("all good" if not bad else f"{bad} BAD"); sys.exit(bool(bad))
