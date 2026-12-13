"""T018-T020: idle time of each card during the prompt, by (kernel before, kernel after) the gap, and the large copies.
usage: nsys_prompt_idle.py <sqlite> [top]"""
import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1]); top = int(sys.argv[2]) if len(sys.argv) > 2 else 8
names = dict(c.execute("select id,value from StringIds"))
K = c.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
M = c.execute("select start,end,deviceId,streamId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
t = [k for k in K if names[k[3]] == "gr_norm_rows_k"]; t0, t1 = t[0][0], max(k[1] for k in t)
for d in (0, 1):
    r = [k for k in K if k[2] == d and t0 <= k[0] <= t1]; gap = collections.defaultdict(list); cur, prev = r[0][1], names[r[0][3]]
    for s, e, _, n in r[1:]:
        if s > cur: gap[(prev, names[n])].append(s - cur)
        if e > cur: cur, prev = e, names[n]
    tot = sum(map(sum, gap.values()))
    print(f"dev {d}: prompt {(t1-t0)/1e6:.0f} ms, idle {tot/1e6:.0f} ms ({100*tot/(t1-t0):.1f}%), {len(r)} launches")
    for k, v in sorted(gap.items(), key=lambda x: -sum(x[1]))[:top]: print(f"  {sum(v)/1e6:7.1f} ms {len(v):6d} x {sum(v)/len(v)/1e3:8.1f} us  {k[0]} -> {k[1]}")
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for s, e, dd, sm, ck, b in M:
        if dd == d and t0 <= s <= t1 and b >= 1 << 20: a = agg[(ck, sm)]; a[0] += 1; a[1] += e - s; a[2] += b
    for k, a in sorted(agg.items(), key=lambda x: -x[1][2])[:4]: print(f"   {({1: 'h2d', 2: 'd2h', 8: 'd2d'}).get(k[0], k[0])} stream {k[1]}: {a[0]} copies, {a[2]/2**30:.1f} GiB, {a[1]/1e6:.0f} ms, {a[2]/a[1]:.2f} GB/s")
