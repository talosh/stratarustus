import sqlite3,sys,statistics as S
d=sqlite3.connect(sys.argv[1]); q=lambda s:d.execute(s).fetchall(); names=dict(q("select id,value from StringIds"))
K=q("select k.start,k.end,k.deviceId,k.shortName,r.start,r.end from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId order by k.start")
C=q("select c.start,c.end,c.deviceId,c.bytes,r.start,c.copyKind from CUPTI_ACTIVITY_KIND_MEMCPY c join CUPTI_ACTIVITY_KIND_RUNTIME r on c.correlationId=r.correlationId order by c.start")
f=[[k for k in K if k[2]==c and names[k[3]]=="fetch_k"] for c in(0,1)]
o=[[k for k in C if k[2]==c and k[5]==2 and k[3]>2.9e6] for c in(0,1)]
mm=[[k for k in K if k[2]==c and names[k[3]] in("mm_k","mix_k")] for c in(0,1)]
print([len(x) for x in f+o])
for c in(0,1):
    n=min(len(f[c]),len(o[1-c])); W=[];L=[];P=[];D=[];Q=[]
    for i in range(1,n):
        s=f[c][i][0]; W.append((s-o[1-c][i][1])/1e3); L.append((s-f[c][i][4])/1e3); P.append((s-f[c][i-1][1])/1e3); D.append((o[1-c][i][1]-o[1-c][i][0])/1e3); Q.append((o[1-c][i][0]-o[1-c][i][4])/1e3)
    m=lambda v:"%.0f / %.0f / %.0f"%tuple(sorted(v)[int(len(v)*p)] for p in(.1,.5,.9))
    print(f"card {c}: fetch starts after the other card's copy {m(W)} us; after its own launch {m(L)}; after the fetch before {m(P)}; copy out lasts {m(D)}, starts {m(Q)} after its launch")
    lim=[min((w,'copy'),(l,'launch'),(p,'before'))[1] for w,l,p in zip(W,L,P)]; print("   last thing before it:",{k:lim.count(k) for k in set(lim)})
