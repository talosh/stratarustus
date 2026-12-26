# all experts: 2-bit exponents under a base per row; which groups need more. W1: 4096 rows x 24 groups; W2: 768 rows x 128 groups, 64 a card
import numpy as np,sys,time
f=np.memmap("/dev/shm/nemo-q8kxl.experts",dtype=np.uint8,mode="r")
E=4096*384*2+4096*24+128*768; t0=time.time(); part,parts=int(sys.argv[1]),int(sys.argv[2])
bad1=[];w2=[];span2=[];mx=[]
for i in range(part,14848,parts):
    x=np.array(f[i*E+4096*384:i*E+E//2]).reshape(4096,24).astype(np.int16)
    s=x.max(1)-x.min(1); bad1.append((int((s>3).sum()),int(s.max())))
    y=np.array(f[i*E+E//2+4096*384:(i+1)*E]).reshape(128,768).astype(np.int16)
    for h in (0,1):
        z=y[64*h:64*h+64]; s=z.max(0)-z.min(0); span2.append(int(s.max()))
        # the base that leaves the fewest elements outside base-3 .. base
        top=z.max(0); best=None
        for d in range(0,4):
            b=top-d; out=(z>b)|(z<b-3); n=out.sum(0)
            if best is None: best,bb=n.copy(),b.copy()
            else: m=n<best; best[m]=n[m]; bb[m]=b[m]
        over=(z<top-3)                       # with the largest as the base
        w2.append((int(over.sum()),int(over.any(1).sum()),int(best.sum())))
b=np.array(bad1); w=np.array(w2); sp=np.array(span2)
np.save(f"/nvme/strata-nemochonk/scratch/exps2.{part}.npy",{"b":b,"w":w,"s":sp},allow_pickle=True)
