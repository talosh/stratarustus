# a profiled addition: kernel time by kind, per card, for each piece (pieces are split at embed_k): dread.py FILE.sqlite
import sqlite3,collections,sys
d=sqlite3.connect(sys.argv[1]); q=lambda s:d.execute(s).fetchall()
names=dict(q("select id,value from StringIds"))
for dev in (0,1):
    K=[(s,e,st,names[n]) for s,e,st,n in q("select start,end,streamId,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=%d order by start"%dev)]
    M=q("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=%d order by start"%dev)
    cut=[k[0] for k in K if k[3]=="embed_k"]; cut=[c for i,c in enumerate(cut) if i==0 or c-cut[i-1]>5e7]+[K[-1][1]+1]
    for a,b in zip(cut,cut[1:]):
        k=[x for x in K if a<=x[0]<b]; c=collections.defaultdict(float); n=collections.Counter()
        for s,e,st,nm in k: c[nm]+=(e-s)/1e6; n[nm]+=1
        # time with at least one kernel running
        busy=0; last=0
        for s,e,_,_ in k:
            if e>last: busy+=(e-max(s,last))/1e6; last=e
        m=[x for x in M if a<=x[0]<b]; h2d=sum(x[2] for x in m if x[3]==1)/1e9; d2h=sum(x[2] for x in m if x[3]==2)/1e9
        print("card %d: %.0f ms to the last kernel, a kernel runs %.0f ms; %.1f GB in, %.2f GB out | "%(dev,(k[-1][1]-a)/1e6,busy,h2d,d2h)+"  ".join("%s %.0f (%d)"%(nm,v,n[nm]) for nm,v in sorted(c.items(),key=lambda t:-t[1])[:18]))
