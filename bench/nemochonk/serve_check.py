#!/usr/bin/env python3
# The NemoChonk engine behind strata-wm's serve protocol: replies, follow-ups, rewinds to checkpoints, penalties, logprobs, a long prompt, a stop.
# A rewound conversation must give the logprobs of a freshly read one, within what two fresh reads differ by. serve_check.py [CONTEXT]
import glob, os, shutil, subprocess, sys, time
R = "/nvme/strata-nemochonk"; M = R + "/models/unsloth-q8kxl"; CTX = sys.argv[1] if len(sys.argv) > 1 else "32768"
shutil.copy(R + "/runs/uses-frozen.f32", R + "/scratch/uses-serve.f32")
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2", WM_NVLINK="0", WM_NEMO_CARD_MIB="16384", WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts", WM_NEMO_USES=R + "/scratch/uses-serve.f32")
err = open(R + "/logs/serve_check.err", "w")
t0 = time.time()
p = subprocess.Popen([os.environ.get("SERVE_BIN", R + "/target/release/strata-wm"), "--serve", "--no-embed", "--max-context", CTX, "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
def line():
    l = p.stdout.readline()
    if not l: print("engine gone; see logs/serve_check.err"); sys.exit(1)
    return l.rstrip()
while True:
    l = line()
    if l.startswith("INFO"): print(l)
    if l.startswith("READY"): print(l, "after %.0f s" % (time.time() - t0)); break
bad = 0
def gen(name, ids, n, keys="", stop_after=0, say=True):
    p.stdin.write("GEN %d %s %s\n" % (n, keys, ",".join(map(str, ids)))); p.stdin.flush()
    out, lp, resume = [], [], 0
    while True:
        l = line(); w = l.split()
        if w[0] == "T":
            out.append(int(w[1]))
            if stop_after and len(out) == stop_after: p.stdin.write("STOP\n"); p.stdin.flush()
        elif w[0] == "LP": lp.append((float(w[1]), {int(x.split(":")[0]): float(x.split(":")[1]) for x in w[2:]}))
        elif w[0] == "RESUME": resume = int(w[1])
        elif w[0] == "ERR": print(name, l); return out, lp, resume, w
        elif w[0] == "DONE":
            if say:
                made, pn, pms, dms, fin, acc, dr = int(w[1]), int(w[2]), float(w[3]), float(w[4]), w[5], int(w[6]), int(w[7])
                print(f"{name:34} {made} tokens ({fin}), prompt {pn} from {resume} in {pms:.0f} ms, reply {(made - 1) / max(dms, 1) * 1e3:.1f} t/s, drafts {acc}/{dr}")
            return out, lp, resume, w
def check(what, ok):
    global bad
    print("  ok  " if ok else "  BAD ", what); bad += not ok
P = [list(map(int, l.split()[1].split(","))) for l in open(R + "/runs/prompts.ids")][:4]
LONG = [int(x) for x in open(R + "/runs/read4096a.ids").read().replace("\n", ",").replace(" ", ",").split(",") if x][:4000]
A = gen("greedy", P[0], 128)
turn = P[0] + A[0]; more = turn + [2] * (A[0][-1] != 2) + [3] + P[1][-30:-1] + [4]
B = gen("follow-up", more, 96); check("the reply before was not read again", B[2] >= len(turn) - 1)
fresh = lambda ids: (gen("(another conversation)", P[2], 8, say=False), gen("read afresh, logprobs", ids, 24, "logprobs=10"))[1]
F1, F2 = fresh(more), fresh(more)
C = gen("rewound, logprobs", more, 24, "logprobs=10"); check(f"the end of the prompt came from a checkpoint ({C[2]} of {len(more)})", C[2] >= len(more) - 3)
import math
def apart(a, b):  # over the positions both replies reach with the same tokens: largest difference of a probability, and of a logprob with the token's probability
    v = []
    for i in range(min(len(a[1]), len(b[1]))):
        for t in set(a[1][i][1]) & set(b[1][i][1]):
            x, y = a[1][i][1][t], b[1][i][1][t]; v.append((abs(math.exp(x) - math.exp(y)), abs(x - y), math.exp(max(x, y))))
        if a[0][i] != b[0][i]: break
    return max(v)[0], max(v, key=lambda w: w[1])[1:], len(v)
for n, x, y in (("fresh / fresh", F1, F2), ("rewound / fresh", C, F1), ("rewound / fresh", C, F2)):
    d = apart(x, y); print(f"        {n}: probabilities up to {d[0]:.3f} apart, logprobs up to {d[1][0]:.2f} (a token of p {d[1][1]:.4f}), {d[2]} compared")
check("rewound = fresh within the noise", apart(C, F1)[0] < max(0.03, 2 * apart(F1, F2)[0]) and C[0][0] == F1[0][0])
S = [gen("sampled, T 1, min-p 0.005", P[3], 128, "temperature=1 min_p=0.005 seed=%d" % s) for s in (1, 2)]; check("two seeds, two replies", S[0][0] != S[1][0])
gen("sampled with penalties", P[3], 128, "temperature=0.7 top_p=0.95 top_k=20 penalty_repeat=1.05 penalty_last_n=256")
g = gen("banned token", P[0], 4, "logit_bias=%d:-100" % A[0][0]); check("the banned first token did not come", g[0][0] != A[0][0])
L = gen("4K prompt", [1, 3] + LONG + [4], 64); L2 = gen("4K prompt, another question", [1, 3] + LONG + [4] + L[0][:10] + [2, 3] + P[1][-20:-1] + [4], 64); check("read from the first question on", L2[2] >= len(LONG))
s = gen("stopped after 20", [1, 3] + LONG[:300] + [4], 400, stop_after=20); check("stopped early", s[3][5] == "cancel" and len(s[0]) < 60)
e = gen("too long", [5] * (int(CTX) + 5), 4); check("refused, the engine lives", e[3][0] == "ERR" and len(gen("after the refusal", P[0], 16)[0]) == 16)
p.stdin.write("QUIT\n"); p.stdin.flush(); check("clean end", p.wait(30) == 0)
print("all good" if not bad else f"{bad} BAD"); sys.exit(bool(bad))
