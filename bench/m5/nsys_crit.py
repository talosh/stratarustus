#!/usr/bin/env python3
"""Where a 4-row verify window's time goes: for the windows after the prompt, time by kernel counted once per instant (overlaps go to
the main stream's kernel), idle gaps charged to the kernel that follows. usage: nsys_crit.py <a.sqlite> [device]"""
import collections, sqlite3, sys
c = sqlite3.connect(sys.argv[1]); n = dict(c.execute("select id, value from StringIds")); d = int(sys.argv[2]) if len(sys.argv) > 2 else 0
r = [(s, e, n[x], gx, st) for s, e, x, gx, st in c.execute("select start, end, shortName, gridX, streamId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start", (d,))]
last = max(e for s, e, x, g, st in r if x == "moe_tc_em_k")
idx = [i for i, x in enumerate(r) if x[0] > last and x[2] == "expand_streams_k"]
w = [r[a:b] for a, b in zip(idx, idx[1:])]
w = [[x for x in v if x[2] != "expand_streams_k"] for v in w if sum(x[2] == "gr_b" or x[2] == "gr_b3" for x in v) >= 80]
w = [v for v in w if sum(x[2] == "moe_down_pt_k" for x in v)]
T, G, K = collections.Counter(), collections.Counter(), collections.Counter(); tot = 0
for v in w[2:]:
    end = next((i for i, x in enumerate(v) if x[2] in ("argmax_shard_k",)), len(v)); v = v[: end + 1]; e0 = v[0][0]; tot += v[-1][1] - v[0][0]
    for s, e, x, g, st in v:
        key = f"{x} {g}"; K[key] += 1
        if s > e0: G[key] += s - e0
        T[key] += max(0, e - max(s, e0)); e0 = max(e0, e)
m = len(w[2:]); print(f"card {d}: {m} windows, {tot / m / 1e6:.2f} ms each (traced)")
for k, v in (T + G).most_common(34): print(f"  {k:30} busy {T[k] / m / 1e3:7.0f} us  idle before {G[k] / m / 1e3:6.0f} us  x{K[k] / m:5.0f}")
