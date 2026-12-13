"""T020: prompt state that lives across requests, through the engine's line protocol: fresh, resume, short resume, cancel in
mid-prompt, resume after the cancel, fresh again. Prints every reply's ids; compare the output of two settings.
usage: serve_turns.py <strata-wm> <trunk.gguf> <ple.gguf> <8k tokens> <32k tokens>   (environment passed on; CTX = context, 40960)"""
import os, subprocess, sys, zlib
b, tr, pl, f8, f32 = sys.argv[1:6]
t8 = open(f8).read().strip().split(","); t32 = open(f32).read().strip().split(",")
p = subprocess.Popen([b, "--serve", "--gpus", "0,1", "--max-context", os.environ.get("CTX", "40960"), tr, pl], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def line():
    l = p.stdout.readline()
    if not l: sys.exit("engine ended")
    return l.split()
while line()[0] != "READY": pass
def gen(name, ids, new=48, stop_at=0):
    p.stdin.write(f"GEN {new} {','.join(ids)}\n"); p.stdin.flush(); out, res, pp = [], 0, 0
    while True:
        w = line()
        if w[0] == "RESUME": res = int(w[1])
        elif w[0] == "PP":
            pp += 1
            if stop_at and pp == stop_at: p.stdin.write("STOP\n"); p.stdin.flush()
        elif w[0] == "T": out.append(w[1])
        elif w[0] == "ERR": sys.exit(name + ": " + " ".join(w))
        elif w[0] == "DONE": break
    print(f"{name}: prompt {len(ids)} resumed {res} end {w[5]} made {len(out)} crc {zlib.crc32(','.join(out).encode()):08x}")
    print(f"{name}: {w[3]} ms prompt", file=sys.stderr); return out
a = gen("fresh 8k", t8); c = t8 + a
a = gen("resume +6000", c + t32[9000:15000]); c = c + t32[9000:15000] + a
a = gen("resume +3", c + t32[100:103]); c = c + t32[100:103] + a
a = gen("resume +2049", c + t32[15000:17049])
gen("cancelled 32k", t32, stop_at=3)
gen("32k after cancel", t32)
gen("fresh 8k again", t8)
p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(60)
