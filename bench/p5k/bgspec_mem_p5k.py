#!/usr/bin/env python3
"""UP5K-2, memory: a compaction memory written with and without speculation (WM_BG_SPEC) beside a long conversation that fills the cards.

    bgspec_mem_p5k.py <strata-wm> <out.json> [arms, default 10]      ($FX fixtures, $MD model directory; production's env from the caller)

The foreground reads 84K tokens (its KV takes what the cards have left), a job arrives during its next reply, and while the job writes, the
foreground grows by 2K tokens and replies again. Every request must finish, and the foreground's greedy ids must not depend on the setting.
"""
import json, os, subprocess, sys, threading, time

FX, MD = os.environ["FX"], os.environ["MD"]
CARDS = os.environ.get("CUDA_VISIBLE_DEVICES")   # a machine with more cards than the engine's two (with CUDA_DEVICE_ORDER=PCI_BUS_ID)
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().replace("\n", ",").split(",") if x.strip()]
big = toks("mix-64k.tokens") + toks("mix-32k.tokens")
fg, more, job = big[:84000], big[84000:86000], big[86000:] + toks("src/src-8k.tokens")
j = lambda x: ",".join(map(str, x))


def run(exe, spec, log):
    p = subprocess.Popen([exe, "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf",
                          f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(log, "w"), text=True, bufsize=1, env=dict(os.environ, WM_BG_SPEC=spec))
    say = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
    used, end = [], threading.Event()

    def watch():
        while not end.is_set():
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"] + (["-i", CARDS] if CARDS else []), capture_output=True, text=True).stdout
            used.append((time.monotonic(), [int(x) for x in o.split()]))
            end.wait(0.3)
    threading.Thread(target=watch, daemon=True).start()
    seen, errs = {"T": [], "JT": []}, []

    def until(first, count=1):
        for line in p.stdout:
            w = line.split()
            if not w:
                continue
            if w[0] in seen:
                seen[w[0]].append((time.monotonic(), int(w[-1]) if w[0] == "JT" else int(w[1])))
            if w[0] in ("ERR", "JERR"):
                errs.append(line.strip()[:200])
                return None
            if w[0] == first:
                count -= 1
                if count == 0:
                    return w
        errs.append("engine gone")
        return None

    r = {"spec": spec}
    try:
        until("READY")
        say(f"GEN 1 {j(fg)}"), until("DONE")
        say("JSHARE 0.5")
        say(f"GEN 300 {j(fg + [198])}"), until("T", 20)
        say(f"JOB m gen 1200 temperature=0.6 top_p=0.95 top_k=20 seed=3 {j(job)}")
        until("DONE")
        r["fg1"] = [t for _, t in seen["T"]][-300:]
        until("JT")                                                                     # the job writes
        t0 = len(seen["JT"])
        seen["T"].clear()
        say(f"GEN 300 {j(fg + [198] + r['fg1'] + more)}"), until("DONE")    # it extends what the engine holds: read on, not again
        r["fg2"] = [t for _, t in seen["T"]]
        r["job_tokens_meanwhile"] = len(seen["JT"]) - t0
        until("JDONE")
        r["job_tokens"] = len(seen["JT"])
        say(f"GEN 50 {j(fg + [198] + r['fg1'] + more + r['fg2'] + [785])}"), until("DONE")                    # and the conversation goes on
    finally:
        try:
            say("QUIT"), p.wait(timeout=60)
        except Exception:  # noqa: BLE001 (the engine is gone: that is the result)
            p.kill()
        end.set()
    r["errors"], r["rc"] = errs, p.returncode
    r["peak_mib"] = [max(u[1][g] for u in used if len(u[1]) == 2) for g in (0, 1)]
    text = open(log).read()
    r["log"] = [x[:200] for x in text.splitlines() if any(k in x for k in ("demoted", "released for memory", "memory:", "out of memory", "OUT_OF_MEMORY", "panic", "promot"))][:12]
    return r


exe, out = sys.argv[1:3]
R = []
for i, s in enumerate(sys.argv[3] if len(sys.argv) > 3 else "10"):
    R.append(run(exe, s, f"{out}.{i}-{s}.log"))
    print({k: v for k, v in R[-1].items() if k not in ("fg1", "fg2")}, flush=True)
    json.dump(R, open(out, "w"))
same = all(r.get("fg1") == R[0].get("fg1") and r.get("fg2") == R[0].get("fg2") for r in R)
ok = same and all(not r["errors"] and r["rc"] == 0 for r in R)
print("foreground ids equal in every run:", same, "|", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
