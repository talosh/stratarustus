import sqlite3, sys, collections
db, ntok = sys.argv[1], int(sys.argv[2])
c = sqlite3.connect(db)
rows = c.execute("select k.deviceId, s.value, k.end-k.start, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id").fetchall()
# decode-phase only: last ntok-ish tokens hard to cut; report whole run per device, and the busy span
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0,0]))
span = {}
for d, n, dt, a, b in rows:
    per[d][n][0] += dt; per[d][n][1] += 1
    lo, hi = span.get(d, (a, b)); span[d] = (min(lo, a), max(hi, b))
for d in sorted(per):
    tot = sum(v[0] for v in per[d].values()); cnt = sum(v[1] for v in per[d].values())
    print(f"dev {d}: kernel time {tot/1e6:.1f} ms over span {(span[d][1]-span[d][0])/1e6:.1f} ms, {cnt} launches")
    for n, (t, k) in sorted(per[d].items(), key=lambda x: -x[1][0])[:18]:
        print(f"  {t/tot*100:5.1f}%  {t/1e6:8.1f} ms  {k:7d}  avg {t/k/1e3:7.2f} us  {n}")
