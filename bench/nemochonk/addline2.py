# layers of additions in a session profile, by place_k (one a MoE layer): from the routing's copy to the host -> staging copies, the inner values' copy, the CPU's outputs
import sqlite3,sys
db=sqlite3.connect(sys.argv[1]); q=lambda s:db.execute(s).fetchall(); lim=float(sys.argv[2]) if len(sys.argv)>2 else 1e9
names=dict(q("select id,value from StringIds"))
K=sorted((s,e,d,names[n]) for s,e,d,n in q("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL"))
C=sorted((s,e,d,k,b) for s,e,d,k,b in q("select start,end,deviceId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"))
D=sorted(set(k[2] for k in K)); t0=K[0][0]
P=[k for k in K if k[3].startswith("place") and k[2]==D[0]]
ch=[]; 
for p in P:
    if ch and p[0]-ch[-1][-1][0]<80e6: ch[-1].append(p)
    else: ch.append([p])
for c in ch:
    a=c[0][0]-40e6; z=c[-1][1]+20e6
    route=[k for k in K if k[3].startswith("route_k") or k[3].startswith("choose")]
    r=[k for k in K if k[2]==D[0] and a<k[0]<z and k[3].startswith("lat_k")]
    H=[x for x in C if x[2]==D[0] and x[3]==1 and x[4]>2e5 and a<x[0]<z]; I=[x for x in C if x[2]==D[0] and x[3]==2 and x[4]>=4096 and a<x[0]<z]
    print("chunk with %d layers, %.1f ms from the first routing to the last output"%(len(c),(c[-1][1]-r[0][1])/1e6 if r else 0))
    print("  layer: routing at | first copy, last copy end (n, MB, busy) | inner_k end | inner values there | CPU's outputs | experts end")
    tot=[0]*6
    for i,p in enumerate(c):
        b=[x for x in r if x[1]<p[0]]
        t=b[-1][1] if b else a
        n=c[i+1][0] if i+1<len(c) else z
        h=[x for x in H if t<x[0]<p[0]]; ik=[k for k in K if k[2]==D[0] and t<k[0]<p[0] and k[3].startswith("inner")]; iv=[x for x in I if t<x[0]<p[0] and x[4]%4096==0]
        o=[k for k in K if k[2]==D[0] and t<k[0]<p[0] and k[3].startswith("outer")]
        f=lambda v:(v-t)/1e6
        first=ik[0] if ik else None
        print("  %2d at %6.1f | %5.2f %5.2f (%3d, %5.0f, %4.1f) | %5.2f | %5.2f | %5.2f | %5.2f"%(i,(t-t0)/1e6,f(h[0][0]) if h else 0,f(h[-1][1]) if h else 0,len(h),sum(x[4] for x in h)/1e6,sum(x[1]-x[0] for x in h)/1e6,f(first[1]) if first else 0,f(iv[-1][1]) if iv else 0,f(p[0]),f(o[-1][1]) if o else 0))
