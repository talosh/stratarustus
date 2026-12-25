# per MoE call on a card: from the routing (end of lookup) to the start of gather = the time the CPU has; gather's length
import sqlite3,sys,numpy as np
for f in sys.argv[1:]:
    c=sqlite3.connect(f"/nvme/strata-nemochonk/scratch/{f}.sqlite"); S=dict(c.execute("select id,value from StringIds"))
    k=[(a,b,S[n]) for a,b,n in c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=0 order by start")]; k=k[len(k)//2:]
    look=None; ov=[]; ga=[]; w1=[]; cur=[]; part={}
    for a,b,n in k:
        if n=="lookup_k": look=b; cur=[]; seg=[]
        elif look:
            seg.append((n,(b-a)/1e3))
            if n=="w1_k": cur.append((b-a)/1e3)
            if n=="gather_k":
                ov.append((a-look)/1e3); ga.append((b-a)/1e3); w1.append(cur); look=None
                for m,v in seg: part.setdefault(m,[]).append(v)
    p=lambda v:" / ".join(f"{x:.0f}" for x in np.percentile(v,[10,50,90]))
    print(f"{f}: {len(ov)} calls; routing to sum {p(ov)} us, sum {p(ga)}; w1 "+", ".join(p([w[i] for w in w1 if len(w)>i]) for i in range(max(map(len,w1)))))
    print("   in between:",", ".join(f"{m} {sum(v)/len(ov):.0f}" for m,v in sorted(part.items(),key=lambda x:-sum(x[1]))[:9]))
