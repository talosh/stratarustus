"""T009: idle time before each kernel (attributed to the kernel that starts after the gap) in the decode phase.
usage: nsys_gaps.py <sqlite> [top]"""
import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1]); top = int(sys.argv[2]) if len(sys.argv) > 2 else 14
rows = c.execute("select k.deviceId, s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start").fetchall()
end = max(r[3] for r in rows if r[1] == "gr_norm_rows_k")
for d in (0, 1):
    rs = [r for r in rows if r[0] == d and r[2] >= end]
    g = collections.defaultdict(list); e = rs[0][2]; prev = None
    for _, n, a, b in rs:
        g[n].append(max(0, a - e)); e = max(e, b)
    span = e - rs[0][2]; tot = sum(map(sum, g.values()))
    print(f"dev {d}: decode span {span/1e6:.0f} ms, idle {tot/1e6:.0f} ms ({100*tot/span:.0f}%), {len(rs)} kernels, median gap {sorted(x for v in g.values() for x in v)[len(rs)//2]/1e3:.2f} us")
    for n, v in sorted(g.items(), key=lambda x: -sum(x[1]))[:top]:
        v.sort(); print(f"  {sum(v)/1e6:7.1f} ms {len(v):6d} x  median {v[len(v)//2]/1e3:6.2f}  p90 {v[int(len(v)*.9)]/1e3:7.2f} us  before {n}")
