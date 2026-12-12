#!/usr/bin/env python3
"""V1: text-only requests must be bitwise unchanged by the vision build.

    MD=<model dir> GPU_LOCK=<lock> python3 bench/serve/vision_text_ab.py <old strata-wm> <new strata-wm> [--vision]

Runs each engine in turn over the same line-protocol script (bench/m5/prompts/*.ids, greedy, logprobs=5 so the raw
logits' top entries are compared to the printed digit, plus a sampled seeded request and a prefix-reuse turn) and
compares every T / LP / RESUME line. `--vision` starts the new engine with --vision (the text path must not notice).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MD = os.environ["MD"]
LOCK = os.environ["GPU_LOCK"]
W = [f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]


def ids(name):
    return [int(x) for x in open(f"{ROOT}/bench/m5/prompts/{name}.ids").read().replace("\n", ",").split(",") if x.strip()]


def script():
    out = []
    for n in ("l4-prose", "l4-code1", "l4-json", "ttft-512", "ctx-1900"):
        p = ids(n)
        out.append(f"GEN 48 logprobs=5 {','.join(map(str, p))}")
    p = ids("l4-prose")
    out.append(f"GEN 32 temperature=0.7 top_k=20 top_p=0.9 seed=7 {','.join(map(str, p))}")
    out.append(f"GEN 24 logprobs=3 {','.join(map(str, p + [198, 785, 1150]))}")   # extends the state: RESUME
    return out


def run(exe, extra):
    cmd = ["flock", LOCK, exe, "--serve", "--max-context", "40000", "--no-embed", *extra, *W]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1"}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
    head = []
    for line in p.stdout:
        head.append(line.strip())
        if line.startswith("READY"):
            break
    lines = []
    t = time.time()
    for req in script():
        p.stdin.write(req + "\n")
        p.stdin.flush()
        for line in p.stdout:
            w = line.split()
            if w and w[0] in ("T", "LP", "RESUME", "ERR"):
                lines.append(line.strip())
            if w and w[0] in ("DONE", "ERR"):
                lines.append("DONE " + " ".join(w[1:2] + w[5:6]))   # made, finish (timings differ)
                break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=120)
    return head, lines, time.time() - t


def main():
    old, new = sys.argv[1], sys.argv[2]
    extra = ["--vision"] if "--vision" in sys.argv else []
    ho, a, ta = run(old, [])
    hn, b, tb = run(new, extra)
    print("old:", [h for h in ho if h.startswith("INFO")][0][:200])
    print("new:", [h for h in hn if h.startswith("INFO")][0][:200])
    same = a == b
    print(f"{len(a)} lines old ({ta:.1f} s), {len(b)} new ({tb:.1f} s): {'IDENTICAL' if same else 'DIFFERENT'}")
    if not same:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"first difference at line {i}:\n  old {x[:200]}\n  new {y[:200]}")
                break
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
