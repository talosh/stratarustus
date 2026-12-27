# what a window costs by rows and drafter passes: costs.py LOG.. (WM_YIELD=1 bin/yield.sh)
import re,sys,numpy as np,collections
D=[]
for f in sys.argv[1:]:
    n=0
    for l in open(f):
        if l.startswith("yield text"): n=0; continue
        m=re.match(r"yield (\d+) (\d+) (\d+) ([\d.]+) (\d+) (\d+)",l)
        if m:
            n+=1
            if n>40: D.append([float(v) for v in m.groups()])
D=np.array(D); g=collections.defaultdict(list)
for w in D: g[(int(w[1]),int(w[4]),int(w[5])>0)].append(w[3])
for k in sorted(g):
    if len(g[k])>=15: print("rows %d, passes %d%s: median %.2f, mean %.2f, n %d"%(k[0],k[1],", copied" if k[2] else "",np.median(g[k]),np.mean(np.minimum(g[k],3*np.median(g[k]))),len(g[k])))
o=D[D[:,5]==0]; A=np.c_[np.ones(len(o)),o[:,1]-1,o[:,4]]; y=np.minimum(o[:,3],25); x,*_=np.linalg.lstsq(A,y,rcond=None); print("base %.2f, a row %.2f, a pass %.2f"%tuple(x))
