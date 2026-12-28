# turnq.py IDS TRUNK PLE REPS arm.. : time to the first token of a turn with K new tokens on a 20K conversation; arm = name=binary[,ENV=val..]
import json, os, zlib, statistics as st, subprocess, sys, time
NEW = [int(x) for x in os.environ.get("NEW", "8,16,24,32,40,56,72,100,130,200,300,500,900").split(",")]
ids_f, trunk, ple, reps, arms = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
t = [int(x) for x in open(ids_f).read().split(",")]; IM = 248045; BASE = int(os.environ.get("BASE", 20000))
def run(exe, env):
    e = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", **env}
    p = subprocess.Popen([exe, "--serve", "--max-context", "65536", "--no-embed", trunk, ple], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.environ.get("ERR", "/dev/null"), "w"), text=True, env=e)
    def gen(q, new):
        t0 = time.perf_counter(); p.stdin.write(f"GEN {new}  {','.join(map(str, q))}\n"); p.stdin.flush(); first, toks, res = None, [], 0
        for l in p.stdout:
            w = l.split()
            if w[0] == "T": first = first or time.perf_counter() - t0; toks.append(int(w[1]))
            elif w[0] == "RESUME": res = int(w[1])
            elif w[0] == "ERR": sys.exit(l)
            elif w[0] == "DONE": return (first * 1e3, (time.perf_counter() - t0) * 1e3), toks, res
        sys.exit("engine ended")
    for l in p.stdout:
        if l.startswith("READY"): break
    c = t[:BASE] + [IM] + t[100:103]; c += gen(c, 24)[1]; at = BASE + 100; out = {}; rp = []
    for r in range(reps + 1):
        for k in NEW:
            q = c + t[at:at + k] + [IM] + t[100:103]; ms, toks, res = gen(q, 12); assert res >= len(c) - 1, (res, len(c))
            rp.append(toks)
            if r: out.setdefault(k, []).append(ms)
            c = q + toks; at = (at + k) % 30000
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(60); return out, rp
res, ref = {}, None
for a in arms:
    name, v = a.split("=", 1); exe, *env = v.split(","); o, rp = run(exe, dict(x.split("=", 1) for x in env)); ref = ref or rp; print(name, "replies", zlib.crc32(repr(rp).encode()), "same as the first arm:", sum(x == y for x, y in zip(ref, rp)), "of", len(ref), flush=True)
    for k, x in o.items(): res.setdefault(name, {}).setdefault(k, []).extend(x)
print("new tokens      " + "".join(f"{k:>7}" for k in NEW))
for n, o in res.items():
    for j, w in enumerate(("", " whole")): print(f"{n + w:16}" + "".join(f"{st.median(x[j] for x in o[k]):7.{1 if j == 0 else 0}f}" for k in NEW))
