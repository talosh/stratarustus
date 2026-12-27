# NM113: overlap of model and drafter when the drafter's list holds the R best of each of the 32 runs of a card's 40,960 scores. qlist.py REC
import sys,numpy as np
W=3+128+5*129; raw=np.fromfile(sys.argv[1],np.uint32).reshape(-1,W); N=len(raw); F=lambda a:a.copy().view(np.float32).astype(np.float64)
start=np.r_[True,raw[1:,1]!=raw[:-1,1]+1]; tid=np.cumsum(start)-1
def cut(l,ok):
    e=np.where(ok,np.exp(l-np.where(ok,l,-np.inf).max(1,keepdims=True)),0.); e*=e>=.005; return e/e.sum(1,keepdims=True)
m=raw[:,3:131].reshape(N,64,2); P=cut(F(m[:,:,0].reshape(-1)).reshape(N,64),np.ones((N,64),bool)); Pt=m[:,:,1]
for k in (0,1):
    b=raw[:,131+129*k:131+129*(k+1)][:,1:].reshape(N,64,2); l=F(b[:,:,0].reshape(-1)).reshape(N,64); t=b[:,:,1].astype(np.int64); j=np.minimum(np.arange(N)+k,N-1); ok=tid[j]==tid
    card=np.where(t<65536,t//32768,t//65536%2); place=np.where(t<65536,t%32768+8192,t*7919%8192); run=card*32+place//1280; thread=place%256+1000*run
    # a thread offers one of its five; then the R best of a run (lists are sorted)
    first=np.array([[thread[i,a] not in thread[i,:a] for a in range(64)] for i in range(N)])
    rank=np.array([[ (run[i,:a][first[i,:a]]==run[i,a]).sum() for a in range(64)] for i in range(N)])
    for R in (1,2,3,4,8,64):
        q=cut(l,first&(rank<R) if R<64 else np.ones_like(first)); o=np.zeros(N)
        for a in range(64): o+=np.minimum(q,(t==Pt[j,a][:,None])*P[j,a][:,None]).sum(1)
        print("depth %d, %2d of a run: overlap %.4f"%(k+1,R,o[ok].mean()))
