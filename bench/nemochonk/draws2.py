# best-token against drawn drafts from draws.sh logs: pooled over replies, paired by prompt, with the spread of the differences
import re,sys
import numpy as np
D={}
for f in sys.argv[1:]:
    for l in open(f):
        m=re.match(r"round (\d+) drafts \d+ prompt (\d+): .*?; reply ([\d.]+) t/s, (\d+) windows of ([\d.]+) ms with ([\d.]+) tokens, (\d+) % of drafts taken; ([\d.]+) % of experts in VRAM, ([\d.]+) and ([\d.]+) halves computed and ([\d.]+) halves copied a window; launch ([\d.]+), routings ([\d.]+), experts ([\d.]+), end ([\d.]+), tier ([\d.]+), capture ([\d.]+)",l)
        if m: D[(f,int(m[1]),int(m[2]))]=[float(x) for x in m.groups()[2:]]
names="t/s windows ms tok/win taken%% inVRAM W1cpu W2cpu copied launch routings experts end tier capture".split()
def pool(k):
    v=np.array([D[x] for x in D if x[1]%2==k]); n=v[:,1]; tok=(n*v[:,3]).sum(); ms=(n*v[:,2]).sum()
    a=np.average(v,axis=0,weights=n); d=(v[:,3]-1)/(v[:,4]/100)   # drafts a window
    return tok/ms*1000,ms/n.sum(),tok/n.sum(),np.average(d,weights=n),a
for k,s in ((0,"best"),(1,"drawn")):
    t,ms,tok,d,a=pool(k); print(f"{s:6} {t:.1f} t/s, {ms:.2f} ms a window, {tok:.3f} tokens, {d:.2f} drafts, "+", ".join(f"{n} {x:.2f}" for n,x in zip(names[5:],a[5:])))
# paired by (round pair, prompt): ln ratio of t/s
r=[]
for (f,q,p),v in D.items():
    if q%2==0 and (f,q+1,p) in D: w=D[(f,q+1,p)]; r.append((p,np.log(w[0]/v[0]),np.log(w[3]/v[3]),np.log(w[2]/v[2])))
r=np.array(r); print(f"pairs {len(r)}: t/s {r[:,1].mean()*100:+.1f} % +- {r[:,1].std()/len(r)**.5*100:.1f}, tokens a window {r[:,2].mean()*100:+.1f} +- {r[:,2].std()/len(r)**.5*100:.1f}, ms a window {r[:,3].mean()*100:+.1f} +- {r[:,3].std()/len(r)**.5*100:.1f}")
for p in range(12):
    x=r[r[:,0]==p]; print(f"  prompt {p:2}: t/s {x[:,1].mean()*100:+5.1f} %, tokens {x[:,2].mean()*100:+5.1f}, ms {x[:,3].mean()*100:+5.1f}")
