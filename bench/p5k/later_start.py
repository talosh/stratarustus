#!/usr/bin/env python3
"""UR5K-7, memory: a conversation that grows from 82K to 116K tokens while a compaction runs beside it: later_start.py <strata-wm> <out.json> [KEY=VALUE ..]
($FX, $MD, $CFG as in reply_ab.py; $SHARE of the engine for the job, $MEMORY tokens written.) The job is production's: a memory written from 57K tokens, the compacted conversation read (55K), a catch-up (+3K), then the
next request adopts it. PASS: every request of the conversation is answered, it reached 116K, all three parts of the job ended and the engine lives; failed jobs and the lowest free memory are reported."""
import json, os, queue, subprocess, sys, threading, time
FX, MD, cfg = os.environ["FX"], os.environ["MD"], json.load(open(os.environ["CFG"]))
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().replace("\n", ",").split(",") if x.strip()]
A = toks("mix-64k.tokens") + toks("mix-32k.tokens") + toks("src/src-8k.tokens") + toks("mix-8k.tokens")
A += A[5000:20000]
TURN = [248046, 198, 248045, 846, 198]           # <|im_end|> <|im_start|> role: the engine keeps its checkpoints at a prompt's last turn
def talk(n):
    out = []
    for i in range(0, 200000, 2195):             # turns of 2,200 tokens; a prompt ends at a turn's start
        if len(out) + 2200 > n: return out
        out += A[i:i + 2195] + TURN
B = [9] + toks("mix-32k.tokens") + toks("src/src-8k.tokens") + toks("mix-64k.tokens")[:20000]; C = [11] + B[3000:]
env = {**os.environ, **{k: v for k, v in cfg["env"].items() if k.startswith(("WM_", "CUDA_"))}, **dict(a.split("=", 1) for a in sys.argv[3:])}
log = sys.argv[2] + ".log"
p = subprocess.Popen([sys.argv[1], "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, bufsize=1, env=env)
fg, jobs, free, over = queue.Queue(), queue.Queue(), [], threading.Event()
def read():
    for l in p.stdout:
        w = l.split()
        if w: (jobs if w[0][0] == "J" else fg).put(w)
    fg.put(["GONE"]); jobs.put(["GONE"])
def watch():
    while not over.wait(0.25):
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        free.append([int(x) for x in o.split()])
threading.Thread(target=read, daemon=True).start()
say = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
t0 = time.monotonic(); R = dict(requests=[], jobs=[])
def gen(n, x):
    say(f"GEN {n} temperature=1.0 top_k=20 top_p=0.95 seed=5 {','.join(map(str, x))}")
    while True:
        w = fg.get(timeout=300)
        if w[0] in ("DONE", "ERR", "GONE"):
            R["requests"].append([len(x), w[0], round(time.monotonic() - t0, 1)])
            if w[0] == "GONE": raise SystemExit(f"FAIL: the engine ended, see {log}")
            return w
def job_end():
    while True:
        try: w = jobs.get_nowait()
        except queue.Empty: return None
        if w[0] in ("JDONE", "JERR", "GONE"):
            R["jobs"].append(w[:7]); return w
while fg.get(timeout=300)[0] != "READY": pass
threading.Thread(target=watch, daemon=True).start()
n = 83600; gen(100, talk(n)); say(f"JSHARE {os.environ.get('SHARE', '0.45')}")
parts = [f"JOB m gen {os.environ.get('MEMORY', '2500')} temperature=0.6 top_p=0.95 top_k=20 seed=3 {','.join(map(str, B[:57000]))}", f"JOB p0 prefill {','.join(map(str, C[:55000]))}", f"JOB p1 prefill {','.join(map(str, C[:58000]))}"]
say(parts[0]); at = 0; stop = time.monotonic() + 330
while time.monotonic() < stop:
    n = n + 2200 if n < 116600 else n - 4400
    gen(130, talk(n)); time.sleep(0.4)
    w = job_end()
    if w:
        at += 1
        if at == 3: break
        say(parts[at])
adopted = gen(130, C[:58600] + TURN); say("QUIT"); p.wait(timeout=60); over.set()
text = open(log).read(); bad = [r for r in R["requests"] if r[1] != "DONE"]; done = [j[1] for j in R["jobs"] if j[0] == "JDONE"]
short = max(r[0] for r in R["requests"]) < 116000 or len(R["jobs"]) < 3    # then it did not test what it is for
R.update(free=[min(f[i] for f in free) for i in (0, 1)], paged=text.count("back to paged KV"), again=text.count("reading the prompt again"), seconds=round(time.monotonic() - t0),
         failed=text.count("failed:"), adopt=text.count("adopt"))
json.dump(R, open(sys.argv[2], "w"))
print(f"{'FAIL' if bad else 'NOT TESTED' if short else 'PASS'}: {len(R['requests'])} requests up to {max(r[0] for r in R['requests'])} tokens, {len(bad)} refused | jobs {[(j[0], j[1]) for j in R['jobs']]} | lowest free MiB {R['free']} | "
      f"back to paged KV {R['paged']}, read again {R['again']} | {R['seconds']} s")
sys.exit(bool(bad) or short)
