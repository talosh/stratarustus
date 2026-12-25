import sqlite3,collections,sys
d=sqlite3.connect(sys.argv[1]); q=lambda s:d.execute(s).fetchall()
names=dict(q("select id,value from StringIds"))
K=q("select start,end,deviceId,streamId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")
ex=[k for k in K if names[k[4]]=="expert_k"]; t0=min(k[0] for k in K if names[k[4]] in("unpack_k","unpack8_k")); t1=max(k[1] for k in K if names[k[4]] in("put_k","write_k") and k[0]<t0+6e9)
print("window %.0f ms"%((t1-t0)/1e6))
C=q("select start,end,deviceId,streamId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start")
for dev in sorted({k[2] for k in K}):
    ks=[k for k in K if k[2]==dev and k[0]>=t0 and k[1]<=t1]; c=collections.Counter(); n=collections.Counter()
    for k in ks: c[names[k[4]]]+=k[1]-k[0]; n[names[k[4]]]+=1
    print("dev",dev,"kernels %.0f ms"%(sum(c.values())/1e6), ", ".join(f"{a} {b/1e6:.0f} ({n[a]})" for a,b in c.most_common(14)))
    h=[x for x in C if x[2]==dev and x[0]>=t0 and x[1]<=t1 and x[4]==1]; big=[x for x in h if x[5]>100000]
    busy=sum(x[1]-x[0] for x in big); print("   h2d %.1f GB in %.0f ms busy = %.1f GB/s; other copies %.0f ms"%(sum(x[5] for x in big)/1e9,busy/1e6,sum(x[5] for x in big)/max(busy,1),sum(x[1]-x[0] for x in C if x[2]==dev and x[4]!=1 and x[0]>=t0 and x[1]<=t1)/1e6))
    # overlap of kernels and copies
    ev=[(k[0],0,1) for k in ks]+[(k[1],0,-1) for k in ks]+[(x[0],1,1) for x in big]+[(x[1],1,-1) for x in big]; ev.sort(); s=[0,0]; last=t0; T=collections.Counter()
    for t,w,v in ev: T[(s[0]>0,s[1]>0)]+=t-last; last=t; s[w]+=v
    print("   both %.0f, only kernels %.0f, only copies %.0f, neither %.0f ms"%tuple(T[k]/1e6 for k in((True,True),(True,False),(False,True),(False,False))))
