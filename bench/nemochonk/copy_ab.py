#!/usr/bin/env python3
# Replies of strata-wm with and without copied drafts (NM49), interleaved over whole server runs: copy_ab.py OUT [ORDER=01 10] [TOKENS]. Agent prompts, greedy and sampled (fixed seeds).
import glob, os, shutil, subprocess, sys, time
R = "/nvme/strata-nemochonk"; M = R + "/models/unsloth-q8kxl"; order = sys.argv[2] if len(sys.argv) > 2 else "0110"; N = int(sys.argv[3]) if len(sys.argv) > 3 else 500
P = [l.split() for l in open(R + "/runs/" + os.environ.get("IDS", "agent") + ".ids")]
out = open(sys.argv[1], "w")
def say(*a): print(*a, file=out, flush=True)
for o in order:
    shutil.copy(R + "/runs/uses-frozen.f32", R + "/scratch/uses-ab.f32")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2", WM_NVLINK="0", WM_NEMO_CARD_MIB="16384", WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts", WM_NEMO_USES=R + "/scratch/uses-ab.f32", WM_COPY=o)
    p = subprocess.Popen([os.environ.get("SERVE_BIN", R + "/target/release/strata-wm"), "--serve", "--no-embed", "--max-context", "32768", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-*.gguf"),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(R + "/logs/copy_ab.err", "a"), text=True, env=env)
    while not (l := p.stdout.readline()).startswith("READY"):
        if not l: say("engine gone"); sys.exit(1)
    for kind, keys in (("greedy", "temperature=0"), ("sampled", "temperature=0.7 top_p=0.95 seed=11")):
        tot = [0, 0.0]
        for name, ids in P:
            p.stdin.write("GEN %d %s %s\n" % (N, keys, ids)); p.stdin.flush(); toks = []
            while True:
                w = p.stdout.readline().split()
                if not w: say("engine gone"); sys.exit(1)
                if w[0] == "T": toks.append(w[1])
                if w[0] in ("ERR", "ERROR"): say(" ".join(w))
                if w[0] == "DONE": break
            made, dec, acc, dr = int(w[1]), float(w[4]), int(w[6]), int(w[7]); tot[0] += made - 1; tot[1] += dec
            say("copy %s %s %s: %d tokens, %.1f t/s, drafts %d/%d, %s" % (o, kind, name, made, (made - 1) / dec * 1e3, acc, dr, w[5]))
        say("== copy %s %s: %.1f t/s" % (o, kind, tot[0] / tot[1] * 1e3))
    p.stdin.write("QUIT\n"); p.stdin.close(); p.wait(30)
say("END")
