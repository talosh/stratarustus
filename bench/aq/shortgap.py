# shortgap.py SQLITE: the last turn: long gaps of card 1's kernels in and around the prompt pass, and what the host's CUDA calls took meanwhile
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); nm=dict(c.execute("select id,value from StringIds"))
k=c.execute("select start,end,deviceId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
api=c.execute("select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
pf=[x for x in k if "moe_tc" in nm[x[3]]]; runs=[]
for x in pf:
    if runs and x[0]-runs[-1][1]<5e6: runs[-1][1]=max(runs[-1][1],x[1]); runs[-1][2]+=1
    else: runs.append([x[0],x[1],1])
a,b,_=[r for r in runs if r[2]>60][-1]
d1=max(x[2] for x in k); ev=sorted((x[0],x[1],nm[x[3]]) for x in k if x[2]==d1 and a-60e6<x[0]<b+60e6)
print("pass %.1f ms"%((b-a)/1e6)); e=ev[0][1]; prev=ev[0][2]
for s,f,n in ev[1:]:
    if s-e>150e3:
        t=collections.Counter(); q=collections.Counter()
        for x in api:
            if x[1]>e and x[0]<s: g=(min(x[1],s)-max(x[0],e)); t[nm[x[2]].split("_v")[0]]+=g; q[nm[x[2]].split("_v")[0]]+=1
        print("%7.2f ms: gap %.2f after %-22s before %-22s | %s"%((e-a)/1e6,(s-e)/1e6,prev[:22],n[:22]," ".join("%s %dx %.2f"%(y[:22],q[y],z/1e6) for y,z in t.most_common(4))))
    if f>e: e,prev=f,n
t=collections.Counter(); q=collections.Counter()
for x in api:
    if a-20e6<x[0]<b+20e6: t[nm[x[2]].split("_v")[0]]+=x[1]-x[0]; q[nm[x[2]].split("_v")[0]]+=1
print("host calls from 20 ms before to 20 ms after:"," ".join("%s %dx %.1f ms;"%(y,q[y],z/1e6) for y,z in t.most_common(14)))
