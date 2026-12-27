# graph launches against the kernels they start: launches.py FILE.sqlite
import sqlite3,sys,collections,numpy as np,bisect
c=sqlite3.connect(sys.argv[1]); N=dict(c.execute("select id,value from StringIds"))
k=[(s,e,N[n],d,g,co) for s,e,n,d,g,co in c.execute("select start,end,shortName,deviceId,graphNodeId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
r=[(s,e,N[n],co,t) for s,e,n,co,t in c.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
by=collections.defaultdict(list)
for x in k: by[x[5]].append(x)
G=collections.defaultdict(list)
for s,e,n,co,t in r:
    if "GraphLaunch" in n and by.get(co):
        v=by[co]; G["draft" if len(v)<80 else "model"].append(((e-s)/1e3,(v[0][0]-s)/1e3,len(v),(v[-1][1]-v[0][0])/1e3,v[0][2]))
for q,v in G.items():
    a=np.array([x[:4] for x in v]); print("%-6s %6d launches: call takes %.0f us (median), first kernel %.0f us after the call began (90%% %.0f), %d kernels, runs %.0f us; first kernel %s"%(q,len(v),np.median(a[:,0]),np.median(a[:,1]),np.percentile(a[:,1],90),np.median(a[:,2]),np.median(a[:,3]),collections.Counter(x[4] for x in v).most_common(2)))
n=collections.Counter(x[2] for x in r); print(n.most_common(14))
# one window's calls
gl=[x for x in r if "GraphLaunch" in x[2]]; z=gl[len(gl)//2][0]
for s,e,n,co,t in r:
    if z-300e3<s<z+3.2e6 and not any(w in n for w in ("Query",)): print("%8.1f %7.1f t%d %s"%((s-z)/1e3,(e-s)/1e3,t%1000,n))
