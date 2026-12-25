#!/usr/bin/env python3
"""UR5K-9, once, with production off: the newest compaction gets back the sections that the length limit cut from it, out of the newest whole memory before it.

    repair_memory.py <home/seamless directory> <strata-api> [--write]      (counts only are printed; --write keeps records.json.bak-before-repair)"""
import json, os, re, shutil, subprocess, sys
d, api = sys.argv[1:3]; f = d + "/records.json"; R = json.load(open(f)); new = max(R, key=lambda r: r["created"]); H = ("## Objectives", "## Facts", "## Identifiers", "## Decisions", "## Pending")
at = next(i for i, m in enumerate(new["replacement"]) if m["role"] == "user"); text = new["replacement"][at]["content"]; i = text.index("## "); mem = text[i:]
older = [r for r in R if r["k"] < new["k"] and new["created"] - r["created"] < 86400]; full = lambda r: next(m["content"] for m in r["replacement"] if m["role"] == "user")
src = max((r for r in older if all(h in full(r) for h in H)), key=lambda r: r["created"]); prev = full(src); prev = prev[prev.index("## "):]
v = json.loads(subprocess.run([api, "--memory-step"], input=json.dumps(dict(op="merged", memory=mem, previous=prev, budget=2050, since=0, cut=not all(h in mem for h in H))), capture_output=True, text=True, env={**os.environ, "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_CURATE_EVERY": "5"}, check=True).stdout)
size = lambda t: {q.split()[0]: len(q.split()) for q in re.split(r"(?m)^## ", t)[1:]}
print("newest: compaction", new["n"], "of", new["k"], "messages", size(mem)); print("whole one before it: compaction", src["n"], size(prev)); print("repaired:", v["carried"], "entries back", size(v["memory"]))
if "--write" in sys.argv:
    shutil.copy2(f, f + ".bak-before-repair"); new["replacement"][at]["content"] = text[:i] + v["memory"]; open(f + ".tmp", "w").write(json.dumps(R)); os.replace(f + ".tmp", f); print("written")
