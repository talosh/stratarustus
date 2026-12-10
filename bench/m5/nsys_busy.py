import sqlite3, sys
db, tail_ms = sys.argv[1], float(sys.argv[2])
c = sqlite3.connect(db)
for d in (0, 1):
    ks = c.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start", (d,)).fetchall()
    endt = ks[-1][1]; lo = endt - tail_ms * 1e6
    ks = [(a, b) for a, b in ks if a >= lo]
    busy = 0; cur_a, cur_b = ks[0]
    for a, b in ks[1:]:
        if a > cur_b: busy += cur_b - cur_a; cur_a, cur_b = a, b
        else: cur_b = max(cur_b, b)
    busy += cur_b - cur_a
    print(f"dev {d}: last {tail_ms} ms: {len(ks)} kernels, busy {busy/1e6:.1f} ms ({busy/(endt-ks[0][0])*100:.0f}%)")
# API side: cudaLaunchKernel / graph launch time
for r in c.execute("select s.value, count(*), sum(r.end-r.start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id group by s.value order by 3 desc limit 6"):
    print("  api", r[0], r[1], f"{r[2]/1e6:.1f} ms")
