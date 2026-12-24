#!/usr/bin/env python3
"""Replies of the new RTX 5000 cards against saved ones: rtx5000_compare.py <runs.json of engine_ab, arms p and t>

p, the P5000 path: all 12 requests as on this machine's P5000s (bench/runs/unified-p5k/speed, 2026-12-23).
t, the Turing path: the greedy requests whose prompts are in the repository, as on the RTX 6000 machine (bench/runs/rtx6000/unify/rtx). The long
fixtures are other files there, and sampled replies depend on the draft depth.
"""
import json, pathlib, sys

root = pathlib.Path(__file__).resolve().parents[2] / "bench/runs"
load = lambda f: json.load(open(f))
table = lambda run: {(r["kind"], r["label"]): r["out"] for r in run["rows"] if r["rep"] == 0}
arm = lambda runs, name: table(next(r for r in runs if r["arm"] == name))
new = load(sys.argv[1])
bad = 0
for name, what, ref, pick in (("p", "P5000 path = the P5000s' replies", arm(load(root / "unified-p5k/speed/runs.json"), "a"), lambda k: True),
                              ("t", "Turing path = the RTX 6000s' replies", arm(load(root / "rtx6000/unify/rtx/runs.json"), "a"), lambda k: k[0] == "greedy" and k[1].startswith("l4-"))):
    got = arm(new, name)
    keys = [k for k in ref if pick(k)]
    diff = [" ".join(k) for k in keys if got.get(k) != ref[k]]
    bad += bool(diff) or not keys
    print(f"{what}: {len(keys) - len(diff)} of {len(keys)}" + (f"; DIFFERENT: {diff}" if diff else ""))
sys.exit(1 if bad else 0)
