#!/usr/bin/env python3
"""T050: a speculative background generation job and speculative foreground requests share the drafter's scratch.
Foreground ids and job ids must each be the same alone and interleaved (JSHARE 0.5).

    python3 bench/serve/bgspec_interleave.py <strata-wm> <out.json> [ENV=V ...]
"""
import json
import os
import subprocess
import sys
import time

from engine_ab import CTX, ROOT, W, ids

env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", "WM_SPEC_LENIENT": "0",
       **dict(a.split("=", 1) for a in sys.argv[3:])}
j = lambda x: ",".join(map(str, x))
P = ROOT / "bench/m5/prompts"
jobs = {"g": f"gen 1500 temperature=0 {j([5] + ids(CTX / 'mix-16k.tokens')[:9000] + [198])}",
        "s": f"gen 1500 temperature=0.6 top_p=0.95 top_k=20 seed=3 {j([6] + ids(CTX / 'mix-8k.tokens') + [198])}"}
fg = []
for i, n in enumerate(("l4-prose", "l4-code1", "l4-json", "ctx-1900")):
    head = [2000 + i] + ids(P / f"{n}.ids")
    fg.append(f"GEN 300 {j(head)}")
    fg.append(f"GEN 300 temperature=0.7 top_k=20 top_p=0.8 seed=7 {j([3000 + i] + head[1:])}")
    fg.append(f"GEN 200 temperature=1.0 top_k=20 top_p=0.95 seed=9 {j(head + [198, 785])}")


class Eng:
    def __init__(self, log):
        self.p = subprocess.Popen([sys.argv[1], "--serve", "--max-context", "147456", "--no-embed", "--vram-reserve-mib", "700",
                                   "--layer-split", "auto", *W], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log, "w"), text=True, env=env, bufsize=1)
        self.job, self.job_done = {}, set()
        for line in self.p.stdout:
            if line.startswith("READY"):
                break

    def send(self, x):
        self.p.stdin.write(x + "\n")
        self.p.stdin.flush()

    def line(self):
        w = self.p.stdout.readline().split()
        if not w:
            sys.exit("engine gone")
        if w[0] == "JT":
            self.job.setdefault(w[1], []).append(int(w[2]))
        if w[0] == "JDONE":
            self.job_done.add(w[1])
        if w[0] in ("JERR", "ERR"):
            sys.exit(" ".join(w))
        return w

    def gen(self, req):
        self.send(req)
        out = []
        while True:
            w = self.line()
            if w[0] == "T":
                out.append(int(w[1]))
            if w[0] == "DONE":
                return out


res = {}
e = Eng(sys.argv[2] + ".log")
res["fg_alone"] = [e.gen(r) for r in fg]
for name, job in jobs.items():
    e.send(f"JOB {name} {job}")
    while name not in e.job_done:
        e.line()
res["job_alone"] = dict(e.job)
e.job.clear()
e.job_done.clear()
# interleaved: each job (made long enough to outlast them) with the foreground requests running over it
res["fg_busy"], res["job_busy"], during = {}, {}, []
for name, job in jobs.items():
    e.job.clear()
    e.send(f"JOB {name}2 {job}")
    e.send("JSHARE 0.5")
    # the job reads its prompt while the foreground is idle (piece sizes change the rounding): only generation interleaves
    while not e.job:
        e.line()
    res["fg_busy"][name] = []
    for r in fg:
        before = sum(map(len, e.job.values()))
        res["fg_busy"][name].append(e.gen(r))
        during.append(sum(map(len, e.job.values())) - before)
    while f"{name}2" not in e.job_done:
        e.line()
    res["job_busy"][name] = e.job[f"{name}2"]
res["job_tokens_during_fg"] = during
e.send("QUIT")
e.p.wait(timeout=180)
fg_diff = [f"{n}:{i}" for n in jobs for i, (a, b) in enumerate(zip(res["fg_alone"], res["fg_busy"][n])) if a != b]
job_diff = [k for k in jobs if res["job_alone"][k] != res["job_busy"].get(k)]
res["fg_differ"], res["job_differ"] = fg_diff, job_diff
json.dump(res, open(sys.argv[2], "w"))
print(f"{len(fg)} foreground requests x {len(jobs)} jobs, differ: {fg_diff}; job tokens made during them: {sum(during)}; "
      f"jobs {[len(res['job_alone'][k]) for k in jobs]} tokens, differ: {job_diff}")
sys.exit(1 if fg_diff or job_diff else 0)
