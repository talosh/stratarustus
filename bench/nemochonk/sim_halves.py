# one ranking for halves: W1 of an expert counts R times its W2 (which needs the W1); budget 2 S halves. CPU: whole miss CPU us, W2 alone HALF us + FIX a layer; halves start
# only after the cards' W1 (50 us after the routing) and after the whole ones
import sys; sys.path.insert(0,"/nvme/strata-nemochonk/scratch")
import numpy as np
from simt8 import W,L,N,base,S
from multiprocessing import Pool
CPU,FIX=115.,20.
def sim(a):
    R,half,gain,lim,hl,DEL,OV=a; heat=base*hl/np.log(2); unit=1.; B=2*(S-48)
    sc=np.concatenate([heat*R,heat]) if R else np.concatenate([heat,heat*.999999]); on=np.zeros(2*N,bool); on[np.argsort(-sc)[:B]]=True
    n0=len(W)//5; wt=nm=nh=cp=0; pend=[]
    for i,(kept,rows,x) in enumerate(W):
        unit*=2**(rows/hl); on[pend]=True; pend=[]
        for j,y in enumerate(L[i]):
            d,c=np.unique(y,return_counts=True); a1=on[d]; a2=a1&on[N+d]; m=(~a1).sum(); h=np.minimum(c[a1&~a2],3); ov=(OV-85. if j<2 else OV)+(25. if R else 0.)
            t=m*CPU+15*(m>0)
            if len(h): t=max(t,DEL)+FIX+((1-.8**h)/.2).sum()*half
            if i>=n0: wt+=max(0,t-ov); nm+=m; nh+=len(h)
        np.add.at(heat,x,unit); d=np.unique(x)
        w1=d[~on[d]]; w2=d[on[d]&~on[N+d]]
        if R: want=np.concatenate([w1,N+w2]); sw=np.concatenate([heat[w1]*R,heat[w2]]); sc=np.concatenate([heat*R,heat])
        else: want=np.concatenate([w1,N+w1]); sw=np.concatenate([heat[w1]]*2); sc=np.concatenate([heat,heat])
        o=np.argsort(-sw)[:lim]; want,sw=want[o],sw[o]
        r=np.flatnonzero(on); k=min(len(want),len(r)-1); r=r[np.argpartition(sc[r],k)[:k+1]]; r=r[np.argsort(sc[r])]
        for q in range(len(want)):
            if sw[q]-sc[r[q]]<=gain*unit: break
            on[r[q]]=False; pend.append(want[q])
        if i>=n0: cp+=len(pend)
    n=len(W)-n0
    return f"W1 x{R:3.1f} half {half:2.0f} us delay {DEL:3.0f} gain {gain:4.2f} lim {lim:3d} hl {hl:3d}: {on[:N].sum():6d} W1 {on[N:].sum():5d} W2; {nm/n:5.1f} whole + {nh/n:5.1f} halves a window, {cp/n:5.1f} half copies; waiting {wt/n/1e3:5.2f} ms"
A=[(R,h,g,64,hl,20.,ov) for ov in (233.,330.) for h in (38.,30.) for R,g,hl in ((0,1.65,64),(6.,3.,256),(6.,1.65,128),(3.,3.,128),(2.,3.,64),(12.,3.,256))]
if __name__=="__main__":
    with Pool(12) as p:
        R=p.map(sim,A);  f=lambda r:float(r.split('waiting')[1].split()[0]); c=lambda r:float(r.split(' half copies')[0].split()[-1])
        for a,r in zip(A,R): print(f'overlap {a[6]:.0f}, half {a[1]:.0f} us:',r.split('hl')[0][:7],'gain',a[2],'hl',a[4],'|',r.split(';')[1],'|',r.split(';')[2])
