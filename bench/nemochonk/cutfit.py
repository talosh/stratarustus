# the stopping rule for a recording with tokens ("draft AT ROWS [p] [tokens]"), costs = mean of measured medians and means
import re,sys,numpy as np
from itertools import product
ids=[[int(x) for x in l.split()[1].split(",")] for l in open("/nvme/strata-nemochonk/runs/yield.ids")]
T=[];last=None
for l in open(sys.argv[1]):
    m=re.match(r"draft (\d+) (\d+) \[(.*?)\] \[(.*?)\]",l)
    if not m: continue
    at=int(m[1])
    if last is None or at!=last+1: T.append([])
    last=at; t=len(T)-1; tok=[int(x) for x in m[4].split(",")]
    T[-1].append(([float(x) for x in m[3].split(",")],[at+1+k<len(ids[t]) and ids[t][at+1+k]==y for k,y in enumerate(tok)]))
med={1:9.0,2:10.8,3:12.75,4:14.95,5:16.85,6:18.8,7:21.2,8:22.95}; mean={1:9.74,2:11.4,3:14.1,4:17.1,5:18.85,6:22.0,7:24.0,8:27.0}
tab={r:(med[r]+mean[r])/2 for r in med}
def run(rule,sel=None):
    tok=ms=w=0; c=[0]*8
    for i0,t in enumerate(T):
        if sel is not None and i0 not in sel: continue
        i=0
        while i<len(t):
            p,o=t[i]; n,ps=rule(p); k=0
            while k<n and o[k]: k+=1
            k=min(k,len(t)-i-1); tok+=k+1; ms+=tab[1+n]+.45*(ps-max(n,1)); w+=1; c[n]+=1; i+=k+1
    return 1e3*tok/ms,tok/w,ms/w,c
def cuts(keep,more,most):
    def r(p):
        a=1.;n=0
        for k in range(most):
            a*=p[k]
            if a<keep: return n,k+1
            n=k+1
            if a<more: break
        return n,n
    return r
print("always 1/2/3: %.1f %.1f %.1f"%tuple(run(lambda p,n=n:(n,n))[0] for n in (1,2,3)))
for most in (3,4,5,7):
    g=sorted(((run(cuts(a,b,most))[0],round(a,2),round(b,2)) for a,b in product(np.arange(.25,.65,.05),np.arange(.5,1.,.05)) if b>=a),reverse=True)
    print("at most",most,[(round(x,1),a,b) for x,a,b in g[:4]],"  .4/.9: %.1f t/s %.2f tokens %.2f ms %s"%run(cuts(.4,.9,most)))
