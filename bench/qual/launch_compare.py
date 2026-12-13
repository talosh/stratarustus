"""T024: do two runs launch the same kernels? Compares, per card, how often each (kernel, grid, block, shared memory) ran, and
the order on every stream for launches outside graphs. usage: launch_compare.py <a.sqlite> <b.sqlite>   (nsys, node trace)"""
import collections, sqlite3, sys
def load(f):
    c = sqlite3.connect(f); n = dict(c.execute("select id, value from StringIds"))
    r = c.execute("select deviceId, streamId, graphNodeId, shortName, gridX, gridY, gridZ, blockX, blockY, blockZ, staticSharedMemory + dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    cnt = collections.Counter((x[0], n[x[3]], *x[4:]) for x in r); seq = collections.defaultdict(list)
    for x in r:
        if not x[2]: seq[(x[0], x[1])].append((n[x[3]], *x[4:]))
    return cnt, seq, len(r)
(ca, sa, na), (cb, sb, nb) = load(sys.argv[1]), load(sys.argv[2])
d = {k: (ca[k], cb[k]) for k in ca.keys() | cb.keys() if ca[k] != cb[k]}
print(f"launches {na} / {nb}; {len(ca)} / {len(cb)} distinct (card, kernel, shape); {len(d)} with a different count")
for k, v in sorted(d.items(), key=lambda x: -abs(x[1][0] - x[1][1]))[:20]: print("  ", k, v)
oa, ob = (sorted(s.values(), key=lambda v: (len(v), v)) for s in (sa, sb))
same = oa == ob; print(f"streams outside graphs {len(oa)} / {len(ob)}: launch order {'identical' if same else 'DIFFERENT'}")
sys.exit(bool(d) or not same)
