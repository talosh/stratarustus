# the second card's idle gaps by the kernels around them, its copies by direction and size, how busy each direction is
import sqlite3,collections,sys
d=sqlite3.connect(sys.argv[1]); q=lambda s:d.execute(s).fetchall(); names=dict(q("select id,value from StringIds"))
K=q("select start,end,deviceId,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")
t0=min(k[0] for k in K if names[k[3]] in("unpack_k","unpack8_k")); dev=max(k[2] for k in K); ks=[k for k in K if k[2]==dev and k[0]>=t0]
g=collections.defaultdict(lambda:[0,0]); e=ks[0][1]
for a,b in zip(ks,ks[1:]):
    e=max(e,a[1]); gap=b[0]-e
    if gap>20000: v=g[names[a[3]]+" -> "+names[b[3]]]; v[0]+=gap; v[1]+=1
for n,(t,c) in sorted(g.items(),key=lambda x:-x[1][0])[:12]: print(f"  idle {t/1e6:6.0f} ms in {c:4d}  {n}")
m=collections.defaultdict(lambda:[0,0,0])
for k,b,t in q(f"select copyKind,bytes,end-start from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId={dev} and start>={t0}"): v=m[({1:'in',2:'out',8:'card'}.get(k,k),b>4e6 and 'big' or b>100000 and 'mid' or 'small')]; v[0]+=b; v[1]+=t; v[2]+=1
for k,v in m.items(): print("  copies",*k,"%.2f GB %.0f ms %d"%(v[0]/1e9,v[1]/1e6,v[2]))
