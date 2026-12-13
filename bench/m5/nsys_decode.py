#!/usr/bin/env python3
"""Decode (or any capture range) by kernel: share of wall time, launches, idle gaps by length and by the kernels around them.
usage: nsys_decode.py <a.sqlite> [top] [from]   (from: only after the last launch of this kernel, e.g. a prompt-only one)   (nsys -t cuda --cuda-graph-trace=node)"""
import collections, sqlite3, sys
c = sqlite3.connect(sys.argv[1]); n = dict(c.execute("select id, value from StringIds")); top = int(sys.argv[2]) if len(sys.argv) > 2 else 18
after = 0
if len(sys.argv) > 3:
    after = max(e for e, x in c.execute("select end, shortName from CUPTI_ACTIVITY_KIND_KERNEL") if n[x] == sys.argv[3])
for d in (0, 1):
    r = [(s, e, n[x]) for s, e, x in c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and start > ? order by start", (d, after))]
    if not r: continue
    wall = r[-1][1] - r[0][0]; busy = e0 = 0; prev = ""
    g = collections.Counter(); gp = collections.Counter(); t = collections.Counter(); k = collections.Counter()
    for s, e, x in r:
        t[x] += e - s; k[x] += 1
        if e0 and s > e0:
            q = s - e0; b = "<2us" if q < 2e3 else "2-5us" if q < 5e3 else "5-20us" if q < 2e4 else "20-100us" if q < 1e5 else ">100us"
            g[b] += q; gp[(prev, x)] += q
        busy += max(0, e - max(s, e0))
        if e > e0: e0, prev = e, x
    print(f"card {d}: {wall / 1e6:.0f} ms, busy {100 * busy / wall:.1f}%, {len(r)} launches; gaps, % of wall: " + ", ".join(f"{a} {100 * g[a] / wall:.1f}" for a in ("<2us", "2-5us", "5-20us", "20-100us", ">100us")))
    for a, b in t.most_common(top): print(f"   {a:34} {100 * b / wall:5.1f}%  {k[a]:6} x {b / k[a] / 1e3:7.1f} us")
    print("   largest gaps: " + "; ".join(f"{a} -> {b} {100 * v / wall:.1f}%" for (a, b), v in gp.most_common(8)))
