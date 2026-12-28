# shortapi.py SQLITE: host calls of the last three turns: per prompt pass, what allocations, graphs and waits cost, by time from the pass's first kernel
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); nm=dict(c.execute("select id,value from StringIds"))
k=c.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
api=[(s,e,nm[n].split("_v")[0]) for s,e,n in c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
pf=[x for x in k if "moe_tc" in nm[x[3]]]; runs=[]
for x in pf:
    if runs and x[0]-runs[-1][1]<5e6: runs[-1][1]=max(runs[-1][1],x[1]); runs[-1][2]+=1
    else: runs.append([x[0],x[1],1])
runs=[r for r in runs if r[2]>60]
for j,(a,b,_) in enumerate(runs):
    if j<len(runs)-3: continue
    lo=runs[j-1][1]+60e6 if j else a-60e6; end=runs[j+1][0]-20e6 if j+1<len(runs) else b+400e6
    t=collections.Counter(); n=collections.Counter()
    for s,e,x in api:
        if a-30e6<s<end and x not in("cudaLaunchKernel",): w="before" if s<a else "in" if s<b else "after"; t[w,x]+=e-s; n[w,x]+=1
    print("pass of %.1f ms"%((b-a)/1e6))
    for w in("before","in","after"): print("   %-6s"%w,"; ".join("%s %dx %.1f"%(x,n[w2,x],y/1e6) for (w2,x),y in t.most_common(40) if w2==w and y>3e5))
    print("   slow calls:"," ".join("%s@%.1f=%.1f"%(x.replace("cuda",""),(s-a)/1e6,(e-s)/1e6) for s,e,x in api if a-30e6<s<end and e-s>1.5e6)[:900])
