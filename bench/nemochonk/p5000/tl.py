# tl.py SQLITE [TOP]: where the cards' time goes in an nsys export: share by kernel (time in which it runs, overlaps split evenly), idle time, gaps by what comes next
import sqlite3,sys,collections
d=sqlite3.connect(sys.argv[1]); S=dict(d.execute("select id,value from StringIds")); top=int(sys.argv[2]) if len(sys.argv)>2 else 30
for dev in (0,1):
    k=[(a,b,S[n]) for a,b,n in d.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,))]
    if not k: continue
    # the read: from the first to the last mm8_k run, long pauses (> 50 ms) cut out
    m=[x for x in k if x[2].startswith(('mm8_k','mm4_k'))]; lo,hi=m[0][0],m[-1][1]
    if len(sys.argv)>4: lo,hi=lo+int(float(sys.argv[3])*1e9),lo+int(float(sys.argv[4])*1e9)
    k=[x for x in k if x[0]>=lo and x[1]<=hi]
    ev=sorted([(a,1,i) for i,(a,b,n) in enumerate(k)]+[(b,-1,i) for i,(a,b,n) in enumerate(k)]); act=set(); t0=lo; share=collections.Counter(); alone=collections.Counter(); idle=0; gaps=collections.Counter(); gn=collections.Counter(); pause=0; last=None
    for t,s,i in ev:
        dt=t-t0
        if act:
            for j in act: share[k[j][2]]+=dt/len(act)
            if len(act)==1: alone[k[next(iter(act))][2]]+=dt
        elif dt>50e6: pause+=dt
        else:
            idle+=dt
            if s>0: gaps[(last,k[i][2])]+=dt; gn[(last,k[i][2])]+=1
        t0=t
        if s>0: act.add(i)
        else: act.discard(i); last=k[i][2]
    tot=hi-lo-pause; cnt=collections.Counter(x[2] for x in k); full=collections.Counter()
    for a,b,n in k: full[n]+=b-a
    print(f"card {dev}: {tot/1e9:.2f} s without pauses, idle {100*idle/tot:.1f} %"); 
    for n,v in share.most_common(top): print(f"  {n:18s} {100*v/tot:5.1f} %  alone {100*alone[n]/tot:5.1f} %  {cnt[n]:7d} runs of {full[n]/cnt[n]/1e3:8.1f} us")
    print("  gaps before (after): "+", ".join(f"{b} ({a}) {100*v/tot:.1f} % {v/gn[(a,b)]/1e3:.0f} us" for (a,b),v in gaps.most_common(14)))
    c=d.execute("select copyKind,sum(bytes),sum(end-start),count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and start>=? and end<=? group by 1",(dev,lo,hi)).fetchall()
    for r in c: print(f"  copies of kind {r[0]}: {r[1]/1e9:.2f} GB in {r[2]/1e9:.2f} s ({100*r[2]/tot:.0f} %), {r[3]}")
