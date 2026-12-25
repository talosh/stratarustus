# matrix products inside real windows, by launch shape: count a window, mean, p10, median; and all other kernels in one line
import sqlite3,sys,collections
for f in sys.argv[1:]:
    c=sqlite3.connect(f); q=c.execute; S=dict(q("select id,value from StringIds")); d=q("select max(deviceId) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    k=q("select start,end,shortName,gridX,blockX,sharedMemoryExecuted,staticSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(d,)).fetchall()
    r=[i for i,x in enumerate(k) if S[x[2]]=="route_k"]; n=60; seg=k[r[-1-30*n]:r[-1]]
    D=collections.defaultdict(list); O=collections.Counter(); prev=None
    for x in seg:
        nm=S[x[2]]
        if nm.startswith("mv"): D[(nm,x[3]//x[4] if x[3]>=x[4] and x[3]%x[4]==0 and x[3]>4096 else x[3],x[4],x[6])].append((x[1]-x[0])/1e3)
        else: O[nm]+=(x[1]-x[0])/1e6/n
    tot=sum(map(sum,D.values()))/n/1e3; print(f"== {f.split('/')[-1]} card {d}: products {tot:.2f} ms a window, other kernels {sum(O.values()):.2f}")
    for a,v in sorted(D.items(),key=lambda z:-sum(z[1])): v.sort(); print(f"  {a[0]:7s} {a[1]:5d} blocks x {a[2]:4d}, shared {a[3]:6d}: {len(v)/n:5.1f} a window, mean {sum(v)/len(v):7.1f}  p10 {v[len(v)//10]:7.1f}  median {v[len(v)//2]:7.1f}  sum {sum(v)/n/1e3:5.2f} ms")
