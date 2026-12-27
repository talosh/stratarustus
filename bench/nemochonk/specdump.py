"""sampled replies to the twelve prompts of runs/yield1.ids, every window's distributions recorded: specdump.py SERVER OUT [DRAFTER.gguf|-] [TOKENS] [SEEDS]; environment as for giveup.sh. Prints reply speed too"""
import glob, os, queue, subprocess, sys, tempfile, threading, time
exe, out = sys.argv[1:3]; dr = sys.argv[3] if len(sys.argv) > 3 else "-"; N = int(sys.argv[4]) if len(sys.argv) > 4 else 400; S = int(sys.argv[5]) if len(sys.argv) > 5 else 1
R = "/nvme/strata-nemochonk/"; M = R + "models/unsloth-q8kxl"; AT = [822,1339,1230,1654,41,41,33,57,34,41,45,31]
P = [[int(x) for x in l.split()[1].split(",")][:a] for l, a in zip(open(R + "runs/yield1.ids"), AT)]
U = tempfile.NamedTemporaryFile(); U.write(open(R + "runs/uses-frozen.f32", "rb").read()); U.flush(); err = open(out + ".err", "w+")
env = dict(os.environ, WM_NEMO_USES=U.name, WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts", WM_NEMO_CARD_MIB="16384", WM_NVLINK="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2")
if out != "-": open(out, "w").close(); env["WM_SPEC_DUMP"] = out
p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "32768", "--model-name", "nemochonk"] + ([dr] if dr != "-" else []) + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env, bufsize=1)
def wait(k):
    n = []
    for l in p.stdout:
        w = l.split()
        if not w: continue
        if w[0] == "T": n.append(time.time())
        if w[0] == "ERR": err.seek(0); sys.exit(l + err.read()[-2000:])
        if w[0] == k: return n
    err.seek(0); sys.exit("the server ended\n" + err.read()[-2000:])
wait("READY"); tot = [0, 0.0]
for s in range(S):
    for i, x in enumerate(P):
        p.stdin.write("GEN %d temperature=1.0 top_k=64 top_p=1.0 min_p=0.005 seed=%d %s\n" % (N, 1000 * s + i, ",".join(map(str, x)))); p.stdin.flush(); n = wait("DONE")
        if len(n) > 60: tot[0] += len(n) - 41; tot[1] += n[-1] - n[40]
p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(30); print("%s: %d tokens, %.1f t/s" % (os.path.basename(out), tot[0], tot[0] / tot[1]))
