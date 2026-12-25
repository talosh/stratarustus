#!/usr/bin/env python3
"""Replays a routing trace (NCX_TRACE_EXPERTS) through expert placement policies: which share of a reply's experts is in VRAM.
Usage: place_sim.py TRACE [--slots 7882,9000,...] [--promote 3]
Policies: static (most used over the whole trace: the best any fixed placement can do), online (decayed use counts, at most
--promote swaps per layer step, starts from the first quarter's counts), belady (evicts the one needed last: upper bound, unlimited swaps)."""
import argparse, collections, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("--slots", default="6500,7882,9000,10500"); ap.add_argument("--promote", type=int, default=3)
ap.add_argument("--decay", default="64,256,1024,4096")
a = ap.parse_args()
steps, prefill = [], 0      # steps: (slot, T, unique ids) of decode
raw = open(a.trace, "rb").read(); o = 0
while o + 16 <= len(raw):
    slot, T, lat, _ = struct.unpack_from("<4i", raw, o); o += 16
    ids = np.frombuffer(raw, "<i4", T * 10, o); o += 40 * T + (1536 * T if lat else 0)
    if T <= 8: steps.append((slot, T, np.unique(ids) + 512 * slot))
    else: prefill += T
need = sum(len(s[2]) for s in steps); rows = sum(s[1] for s in steps if s[0] == 0)
print(f"{len(steps)} decode layer steps, {rows} rows, {need} experts needed ({need / max(rows,1):.0f} a row); prompt rows x layers {prefill}")
cnt = np.zeros(14336)
for s in steps: cnt[s[2]] += 1
print(f"experts ever used in replies: {(cnt > 0).sum()} of 14336")
# how much of a step's need was needed by the same layer's previous step / last 4 / last 16 steps
for w in (1, 4, 16):
    hist = [collections.deque(maxlen=w) for _ in range(28)]; hit = 0
    for slot, T, u in steps:
        seen = set().union(*hist[slot]) if hist[slot] else set()
        hit += sum(e in seen for e in u); hist[slot].append(set(u.tolist()))
    print(f"used again within the layer's last {w:2d} steps: {100 * hit / need:.1f} %")
nxt = [None] * len(steps); last = {}
for i in range(len(steps) - 1, -1, -1):
    nxt[i] = [last.get(int(e), 1 << 60) for e in steps[i][2]]
    for e in steps[i][2]: last[int(e)] = i
import heapq
for n in map(int, a.slots.split(",")):
    top = np.argsort(-cnt, kind="stable")[:n]; inn = np.zeros(14336, bool); inn[top] = True
    line = f"slots {n}: static {100 * cnt[inn].sum() / need:.1f}"
    q = len(steps) // 4; warm = np.zeros(14336)
    for s in steps[:q]: warm[s[2]] += 1
    rest = sum(len(s[2]) for s in steps[q:])
    fix = np.zeros(14336, bool); fix[np.argsort(-warm, kind="stable")[:n]] = True
    line += f" | learned from 1st quarter {100 * sum(fix[s[2]].sum() for s in steps[q:]) / rest:.1f}"
    for hl in map(float, a.decay.split(",")):
        heat = warm.copy(); here = fix.copy(); hit = sw = 0; g = 0.5 ** (1 / (hl * 28)); scale = 1.0; cand = []
        for i, (slot, T, u) in enumerate(steps[q:]):
            hit += here[u].sum(); scale /= g; heat[u] += scale
            miss = u[~here[u]]
            if len(miss):
                if i % 28 < 1 or i == 0 or not len(cand): cand = np.where(here)[0]; cand = cand[np.argsort(heat[cand])][:512].tolist()
                for e in miss[np.argsort(-heat[miss])][: a.promote]:
                    if cand and heat[e] > heat[cand[0]] * 1.1: v = cand.pop(0); here[v] = False; here[e] = True; sw += 1
        line += f" | online hl {hl:.0f}: {100 * hit / rest:.1f} ({sw / max(rows * .75, 1):.1f} swaps/row)"
    here, heap, hit = {}, [], 0
    for i, (slot, T, u) in enumerate(steps):
        for e, x in zip(u.tolist(), nxt[i]):
            if e in here: hit += 1
            here[e] = x; heapq.heappush(heap, (-x, e))
        while len(here) > n:
            x, e = heapq.heappop(heap)
            if here.get(e) == -x: del here[e]
    print(line + f" | belady {100 * hit / need:.1f}")
