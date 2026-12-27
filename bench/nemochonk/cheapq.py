# NM116: what a drafter with cheaper passes (no routed experts of its own) would bring, by how good it is: qsim.py's replay with other window costs
import sys
sys.argv=["qsim","/nvme/strata-nemochonk/runs/qrec.bin","6.6,7.85,9.35,10.8,12.6,13.7",".45"]
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read()
exec(src[:src.index("show(\"no drafts\"")])
import numpy as np
def tune(name,base=None):
    best_=None
    for a in (.1,.2,.3,.4):
        for b in (.2,.35,.5,.6,.7):
            r=replay(drawn(a,b,temp=.8),T,1)
            if best_ is None or r[0]>best_[0][0]: best_=(r,a,b)
    r,a,b=best_; print("%-62s %.1f t/s%s, %.2f tokens, %.2f ms; cuts %g/%g"%(name,r[0],"" if base is None else " (%+.1f %%)"%((r[0]/base-1)*100),r[1],r[2],a,b),flush=True); return r[0]
b0=tune("today"); full=[6.6,7.85,9.35,10.8,12.6,13.7]
keep=[[list(o.q) for o in t] for t in T]; first=lambda ti,j: keep[ti][min(j,len(keep[ti])-1)][0]
def put(f):
    for ti,t in enumerate(T):
        for i,o in enumerate(t):
            o.q=f(ti,i); [o.__dict__.pop(k) for k in list(o.__dict__) if k.startswith("d") and k[1:2].isdigit()]
rng2=np.random.default_rng(3)
for save,slots in ((0.,0.),(.25,.035)):
    ms[:]=[(m-save*max(n,1))*(1-slots) for n,m in enumerate(full)]; idle=(.45-save)*(1-slots)
    lab="passes %.2f ms cheaper%s, "%(save,", 400 slots more" if slots else "")
    put(lambda ti,i: keep[ti][i]); tune(lab+"as good as today",b0)
    # worse: with probability w a depth is as good as the one behind it
    for w in (.5,1.):
        put(lambda ti,i:[keep[ti][i-1][k+1] if i>0 and k<4 and rng2.random()<w else keep[ti][i][k] for k in range(5)]); tune(lab+"%s a depth worse"%("half" if w<1 else "a whole"),b0)
    put(lambda ti,i:[first(ti,i+k) if k==0 or rng2.random()<.5 else keep[ti][i][k] for k in range(5)]); tune(lab+"deeper drafts half way to the first",b0)
