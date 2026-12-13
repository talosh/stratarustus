#!/usr/bin/env python3
"""MTP decode from a graph-level trace (nsys -t cuda --cuda-graph-trace=graph; kernels inside graphs are not slowed by tracing):
per verify window: graph time, idle before it, host launch call, drafter span. usage: nsys_windows.py <a.sqlite> [graphs to use from the end]"""
import sqlite3, statistics as st, sys
c = sqlite3.connect(sys.argv[1]); nm = dict(c.execute("select id, value from StringIds")); last = int(sys.argv[2]) if len(sys.argv) > 2 else 80
g = c.execute("select start, end, correlationId, graphId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where deviceId=0 order by start").fetchall()[-last:]
rt = {x[0]: x[1:] for x in c.execute("select correlationId, start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
k = sorted(x for t in ("KERNEL", "MEMCPY") for x in c.execute(f"select start, end from CUPTI_ACTIVITY_KIND_{t} where deviceId=0 and start > ?", (g[0][0],)))
rows = []
for a, b in zip(g, g[1:]):
    if b[0] - a[1] > 2e7: continue
    m = [x for x in k if a[1] <= x[0] < b[0]]
    if not m: continue
    dr = [x for x in m]
    e = max(x[1] for x in dr); e0 = a[1]; idle = 0
    for s, f in dr:
        if s > e0: idle += s - e0
        e0 = max(e0, f)
    L = rt[b[2]]
    rows.append((a[1] - a[0], dr[0][0] - a[1], e - dr[0][0], idle - (dr[0][0] - a[1]), b[0] - e, L[1] - L[0], b[0] - L[0], b[0] - a[0]))
print(f"{len(rows)} cycles, us (median / mean)")
for n, v in zip(("window graph", "idle: window end -> next work", "drafter and staging span", "  idle inside it", "idle: last work -> window start", "host: graph launch call", "launch call -> graph starts", "cycle"), zip(*rows)):
    print(f"  {n:34}{st.median(v) / 1e3:9.0f}{st.mean(v) / 1e3:9.0f}")
