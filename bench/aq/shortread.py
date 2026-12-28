# shortread.py SQLITE: the last prompt pass (kernels outside graphs between two gaps > 5 ms on card 1): time per kernel, gaps, copies
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); names=dict(c.execute("select id,value from StringIds"))
k=c.execute("select start,end,deviceId,shortName,gridX*1.0,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
dev=sorted({x[2] for x in k}); pf=[x for x in k if "gemm" in names[x[3]] or "moe_tc" in names[x[3]] or "gr_chunk" in names[x[3]]]
runs=[]; 
for x in pf:
    if runs and x[0]-runs[-1][1]<5e6: runs[-1][1]=max(runs[-1][1],x[1]); runs[-1][2]+=1
    else: runs.append([x[0],x[1],1])
runs=[r for r in runs if r[2]>100]; print(len(runs),"passes, ms:"," ".join("%.1f"%((r[1]-r[0])/1e6) for r in runs[-8:]))
a,b,_=runs[-1]
for d in dev:
    v=[x for x in k if x[2]==d and a-2e6<=x[0]<=b+1e6]; t=collections.Counter(); n=collections.Counter(); busy=0; e=0; gaps=collections.Counter()
    for x in sorted(v):
        t[names[x[3]]]+=x[1]-x[0]; n[names[x[3]]]+=1; busy+=max(0,x[1]-max(x[0],e)); 
        if e and x[0]>e: g=(x[0]-e)/1e3; gaps["<2us" if g<2 else "2-5" if g<5 else "5-20" if g<20 else "20-100" if g<100 else ">100"]+=g
        e=max(e,x[1])
    print("card",d,"kernels",len(v),"busy %.1f ms of %.1f"%(busy/1e6,(b-a)/1e6),"gaps (us):",{x:round(y) for x,y in gaps.items()})
    print("   ",", ".join("%s %d x %.1f us"%(x,n[x],y/1e3/n[x]) for x,y in t.most_common(16)))
