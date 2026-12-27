# NM113: how many drafts a window should get: thresholds against a calibrated estimate, and the bound of a perfect rule. qpolicy.py REC
import sys,numpy as np
W=3+128+5*129; K=5
raw=np.fromfile(sys.argv[1],np.uint32).reshape(-1,W); N=len(raw)
F=lambda a:a.copy().view(np.float32).astype(np.float64)
start=np.r_[True,raw[1:,1]!=raw[:-1,1]+1]; tid=np.cumsum(start)-1
row=[6.6,7.85,9.35,10.8,12.6,13.7]; idle=.15
def cut(l,t=1.):
    e=np.exp((l-l[:,:1])/t); e*=e>=.005; return e/e.sum(1,keepdims=True)
P=cut(F(raw[:,3:131].reshape(N,64,2)[:,:,0])); Pt=raw[:,3:131].reshape(N,64,2)[:,:,1]; x=raw[:,0]
px=(P*(Pt==x[:,None])).sum(1); px=np.maximum(px,1e-9)
c=np.zeros((N,K));c2=np.zeros((N,K));hit=np.zeros((N,K),bool);qx=np.zeros((N,K));Q=[];Qt=[];ent=np.zeros((N,K));valid=np.zeros((N,K),bool); at=np.arange(N)
for k in range(K):
    b=raw[:,131+129*k:131+129*(k+1)]; z=F(b[:,:1].reshape(-1)); d=b[:,1:].reshape(N,64,2); l=F(d[:,:,0].reshape(-1)).reshape(N,64); t=d[:,:,1]
    full=np.exp(l-z[:,None]); c[:,k]=full[:,0]; c2[:,k]=full[:,1]; ent[:,k]=-(full*np.log(np.maximum(full,1e-12))).sum(1)
    q=cut(l[:,:32]); Q.append(q); Qt.append(t[:,:32]); j=np.minimum(at+k,N-1); valid[:,k]=(at+k<N)&(tid[j]==tid)
    hit[:,k]=t[:,0]==x[j]; qx[:,k]=(q*(t[:,:32]==x[j][:,None])).sum(1)
pj=np.stack([px[np.minimum(at+k,N-1)] for k in range(K)],1); acc=np.minimum(1,qx/pj)
end=np.array([np.nonzero(tid==t)[0][-1] for t in range(tid[-1]+1)]); first=np.nonzero(start)[0]
def draws(seed):
    r=np.random.default_rng(seed); ok=r.random((N,K))<acc; ratio=np.where(ok,qx/np.stack([q.max(1) for q in Q],1),0.)
    for k in range(K):
        bad=np.nonzero(~ok[:,k])[0]; j=np.minimum(bad+k,N-1)
        # the token drawn then: from max(q - p, 0)
        pq=np.zeros((len(bad),32)); 
        for a in range(64): pq+=(Qt[k][bad]==Pt[j,a][:,None])*P[j,a][:,None]
        res=np.maximum(Q[k][bad]-pq,0); s=res.sum(1); u=r.random(len(bad))*s; pick=(np.cumsum(res,1)<u[:,None]).sum(1).clip(0,31)
        ratio[bad,k]=Q[k][bad,pick]/Q[k][bad].max(1)
    return ok,ratio
D=[draws(s) for s in range(3)]
def run(policy,texts,drawn=True,seeds=3):
    tok=t=w=0
    for s in range(seeds if drawn else 1):
        ok,ratio=D[s] if drawn else (hit,np.ones((N,K)))
        for tx in texts:
            i,e=first[tx],end[tx]-K
            while i<e:
                n,p=policy(i,ratio[i],s); m=0
                while m<n and ok[i,m]: m+=1
                tok+=m+1; t+=row[n]+idle*max(p-max(n,1),0); w+=1; i+=m+1
    return 1e3*tok/t,tok/w,t/w
def thr(keep,more,f=0.,drawn=True):
    def g(i,r,s):
        a=1.;n=0
        for k in range(K):
            b=a*c[i,k]
            if (b<keep if n else c[i,k]<f): return n,k+1
            n=k+1; a=b*(r[k] if drawn else 1.)
            if a<more: return n,n
        return K,K
    return g
A=list(range(tid[-1]+1))
print("today, best token 0.4/0.9        : %.1f t/s %.2f tokens %.2f ms"%run(thr(.4,.9,.4,False),A,False))
print("drawn 0.5/0.8                    : %.1f t/s %.2f tokens %.2f ms"%run(thr(.5,.8),A))
def oracle(drawn):
    def g(i,r,s):
        ok=D[s][0] if drawn else hit; m=0
        while m<K and ok[i,m]: m+=1
        return m,m
    return g
print("perfect rule: best token         : %.1f t/s %.2f tokens %.2f ms"%run(oracle(False),A,False)); print("perfect rule: drawn              : %.1f t/s %.2f tokens %.2f ms"%run(oracle(True),A))
# calibrated: logistic regression a depth at a time, fitted on every other text
lg=lambda v:np.log(np.clip(v,1e-4,1-1e-4)/(1-np.clip(v,1e-4,1-1e-4)))
def feats(i,k,r):
    # what is known after pass k and the draw
    return np.stack([np.ones(len(i)),lg(c[i,k]),np.log(np.maximum(r,1e-4)),np.log(c2[i,k]+1e-4),ent[i,k],lg(c[i,k-1]) if k else np.zeros(len(i))],1)
def fit(X,y,l2=1.):
    w=np.zeros(X.shape[1])
    for _ in range(30):
        p=1/(1+np.exp(-X@w)); H=X.T@(X*(p*(1-p))[:,None])+l2*np.eye(len(w)); w+=np.linalg.solve(H,X.T@(y-p)-l2*w)
    return w
def model(texts,drawn):
    ws=[];nx=[]
    for k in range(K):
        X=[];y=[];Xn=[];yn=[]
        for s in range(3 if drawn else 1):
            ok,ratio=D[s] if drawn else (hit,np.ones((N,K)))
            i=np.nonzero(np.isin(tid,texts)&valid[:,K-1]&(ok[:,:k].all(1)))[0]; X.append(feats(i,k,ratio[i,k])); y.append(ok[i,k])
            if k+1<K: g=i[ok[i,k]]; Xn.append(feats(g,k,ratio[g,k])); yn.append(ok[g,k+1])
        ws.append(fit(np.concatenate(X),np.concatenate(y).astype(float))); nx.append(fit(np.concatenate(Xn),np.concatenate(yn).astype(float)) if k+1<K else None)
    return ws,nx
def cal(m,keep,more):
    ws,nx=m; cache={}
    def g(i,r,s):
        if (i,s) in cache: return cache[i,s]
        a=1.;n=0;out=None
        for k in range(K):
            f=feats(np.array([i]),k,np.array([r[k]]))[0]; b=a/(1+np.exp(-f@ws[k]))
            if b<keep: out=(n,k+1); break
            n=k+1; a=b
            if k+1==K or a/(1+np.exp(-f@nx[k]))<more: out=(n,n); break
        cache[i,s]=out; return out
    return g
for drawn in (False,True):
    ma,mb=model(A[::2],drawn),model(A[1::2],drawn); best=[]
    for keep in (.2,.25,.3,.35,.4):
        for more in (.25,.3,.35,.4,.45,.5):
            # each half with the other's fit
            a=run(cal(ma,keep,more),A[1::2],drawn); b=run(cal(mb,keep,more),A[::2],drawn); best.append((2/(1/a[0]+1/b[0]),keep,more))
    print("calibrated,","drawn     " if drawn else "best token",sorted(best,reverse=True)[:4])
for f in (0.,.1,.2,.3): print("drawn, first draft only above",f,["%.1f"%run(thr(a,b,f),A)[0] for a,b in ((.4,.7),(.4,.8),(.5,.7),(.5,.8),(.5,.85),(.6,.8),(.6,.85))])
