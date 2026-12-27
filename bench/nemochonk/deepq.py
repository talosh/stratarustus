# what a drafter would bring whose deeper drafts were as good as its first one: qsim.py's replay with the k-th draft's distribution at position i replaced by the first one's at i + k.
import sys,io,contextlib
sys.argv=["qsim","/nvme/strata-nemochonk/runs/qrec.bin","6.6,7.85,9.35,10.8,12.6,13.7",".45"]
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read()
cut=src.index("show(\"no drafts\"")
exec(src[:cut])
import numpy as np
def tune(name,temps=(.8,)):
    best_=None
    for temp in temps:
        for a in (.1,.2,.3,.4):
            for b in (.2,.3,.4,.5,.6,.7):
                r=replay(drawn(a,b,temp=temp),T,1)
                if best_ is None or r[0]>best_[0][0]: best_=(r,a,b,temp)
    r,a,b,temp=best_; print("%-52s %.1f t/s, %.2f tokens, %.2f ms a window; drafts %s; cuts %g/%g"%(name,*r[:3]," ".join("%.2f"%v for v in r[3][:6]),a,b))
    return r
base=tune("as it is")
keep=[[list(o.q) for o in t] for t in T]
def put(f):
    for ti,t in enumerate(T):
        for i,o in enumerate(t):
            o.q=f(ti,i,t); [o.__dict__.pop(k) for k in list(o.__dict__) if k.startswith("d") and k[1:2].isdigit()]
first=lambda ti,j: keep[ti][min(j,len(keep[ti])-1)][0]
put(lambda ti,i,t:[first(ti,i+k) for k in range(5)])
r=tune("deeper drafts as good as the first"); print("  +%.1f %%"%((r[0]/base[0]-1)*100))
rng2=np.random.default_rng(3)
# half of the way: each deeper draft is the good one with probability 1/2
put(lambda ti,i,t:[first(ti,i+k) if k==0 or rng2.random()<.5 else keep[ti][i][k] for k in range(5)])
r=tune("half of the way there"); print("  +%.1f %%"%((r[0]/base[0]-1)*100))
