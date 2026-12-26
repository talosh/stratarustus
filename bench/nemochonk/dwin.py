# kernel time per window at depth, by kernel and card: dwin.py FILE.sqlite
import sqlite3,collections,sys
d=sqlite3.connect(sys.argv[1]); q=lambda s:d.execute(s).fetchall()
names=dict(q("select id,value from StringIds"))
K=[(s,e,dev,st,names[n],g) for s,e,dev,st,n,g in q("select start,end,deviceId,streamId,shortName,gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
devs=sorted({k[2] for k in K}); print(len(K),"kernels on",devs)
w=sum(1 for k in K if k[2]==devs[0] and k[4]=="kth_k") or 1
w=max(w,1); heads=collections.Counter(k[4] for k in K if k[2]==devs[0]); 
W=float(sys.argv[2]) if len(sys.argv)>2 else heads["best_k"] or w
print("windows",W)
for dev in devs:
    c=collections.defaultdict(float); n=collections.Counter()
    for s,e,dv,st,nm,g in K:
        if dv==dev: c[nm]+=e-s; n[nm]+=1
    print("card",dev," sum %.2f ms a window"%(sum(c.values())/1e6/W))
    for nm,v in sorted(c.items(),key=lambda t:-t[1])[:26]: print("   %-16s %8.1f us a window  x %6.1f  %7.1f us each"%(nm,v/1e3/W,n[nm]/W,v/1e3/n[nm]))
