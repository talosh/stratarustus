# idle stretches of card 0 by what comes before and after, a window: gaps.py FILE.sqlite
import sqlite3,sys,collections,numpy as np
c=sqlite3.connect(sys.argv[1]); N=dict(c.execute("select id,value from StringIds")); D=min(d for d, in c.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL"))
k=[(s,e,N[n],st) for s,e,n,st in c.execute("select start,end,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(D,))]
# windows: from the drafter's first embed to the last topk kernel; only those shorter than 25 ms
ends=[i for i,x in enumerate(k) if x[2]=="topk_c_k"]; g=collections.defaultdict(list); n=0; tot=[]; busy=[]
for a,b in zip(ends,ends[1:]):
    if k[b][1]-k[a][1]>25e6 or b-a<150: continue
    n+=1; tot.append((k[b][1]-k[a][1])/1e3); at=k[a][1]; prev=k[a][2]; idle=0; s={}
    for x in k[a+1:b+1]:
        if x[0]>at: d=(x[0]-at)/1e3; idle+=d; s[(prev,x[2])]=s.get((prev,x[2]),0)+d
        if x[1]>at: at=x[1]; prev=x[2]
    busy.append(tot[-1]-idle)
    for q,v in s.items(): g[q].append(v)
print(n,"windows of %.0f us, a kernel runs for %.0f, idle %.0f"%(np.mean(tot),np.mean(busy),np.mean(tot)-np.mean(busy)))
for q in sorted(g,key=lambda q:-sum(g[q]))[:16]: print("%-16s -> %-16s %6.1f us a window, median %6.1f where it occurs (%d %%)"%(*q,sum(g[q])/n,np.median(g[q]),100*len(g[q])/n))
