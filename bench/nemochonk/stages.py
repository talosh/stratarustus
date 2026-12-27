# stages.py FILE: inside the rows' blocks of the fused products: when own values were complete, the partner's, the experts' part, the end; against the product's last block, per card
import sys,numpy as np
sys.path.insert(0,"/nvme/strata-nemochonk/scratch"); from fullview import load
f=sys.argv[1]
for c in (0,1):
    t0,t1,k,sm=load(f+".%d"%c); q=lambda a:"p10 %5.1f p50 %5.1f p90 %5.1f mean %5.1f"%(*np.percentile(a,[10,50,90]),np.mean(a))
    x=np.flatnonzero(k==16); o=x[np.argsort(t1[x])]; e=t1[o]; cut=np.flatnonzero(np.diff(e)>12)+1
    A={"mixer":[], "down+experts":[], "down":[]}
    for g in np.split(o,cut):
        a,b=t0[g].min(),t1[g].max()
        def last(kind):
            j=np.flatnonzero((k==kind)&(t0>=a-1)&(t0<=b+1)); return (t1[j].max() if len(j) else np.nan)
        kind=43 if not np.isnan(last(43)) else 45 if not np.isnan(last(45)) else 47
        p=last(kind); up=last(42)
        if np.isnan(p): continue
        A["mixer" if kind==43 else "down" if np.isnan(up) else "down+experts"].append([last(60)-p,last(61)-p,last(62)-p,b-p,up-p])
    print("card",c)
    for n,v in A.items():
        v=np.array(v)
        if not len(v): continue
        print(f"  {n} ({len(v)}), us after the product's last block ended")
        for i,m in enumerate(("own values complete","the other card's","experts' part","end","(experts' way up ended)")):
            if not np.isnan(v[:,i]).all(): print(f"    {m:>24}: {q(v[~np.isnan(v[:,i]),i])}")
