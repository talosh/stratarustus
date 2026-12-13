"""T005-T010: per-kernel GPU time split into prompt and decode. The prompt ends at the last kernel named in PF.
usage: nsys_phase.py <sqlite> [top]"""
import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1]); top = int(sys.argv[2]) if len(sys.argv) > 2 else 16
rows = c.execute("select k.deviceId, s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id").fetchall()
PF = ("gr_norm_rows_k",)
end = max(r[3] for r in rows if r[1] in PF); t0 = min(r[2] for r in rows if r[1] in PF)
for name, lo, hi in (("prompt", t0, end), ("decode", end, 1 << 62)):
    for d in (0, 1):
        rs = [r for r in rows if r[0] == d and r[2] >= lo and r[2] < hi]
        if not rs: continue
        iv = sorted((r[2], r[3]) for r in rs); busy = 0; e = 0
        for a, b in iv: busy += max(0, b - max(a, e)); e = max(e, b)
        span = iv[-1][1] - iv[0][0]; per = collections.defaultdict(lambda: [0, 0])
        for r in rs: per[r[1]][0] += r[3] - r[2]; per[r[1]][1] += 1
        tot = sum(v[0] for v in per.values())
        print(f"{name} dev {d}: span {span/1e6:.0f} ms, busy {100*busy/span:.1f}%, kernels {len(rs)}")
        for n, (t, k) in sorted(per.items(), key=lambda x: -x[1][0])[:top]: print(f"  {t/tot*100:5.1f}% {t/1e6:8.1f} ms {k:6d} x {t/k/1e3:8.1f} us  {n}")
