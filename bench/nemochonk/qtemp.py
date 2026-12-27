# NM113: from which version of the drafter's distribution to draw: q^(1/tau), cut at min_p; replayed with each tau's best cuts. qtemp.py REC
import re
src=open("/nvme/strata-nemochonk/scratch/qpolicy.py").read().split("def draws(seed):")[0]
exec(src)
Lq=[F(raw[:,131+129*k:131+129*(k+1)][:,1:].reshape(N,64,2)[:,:,0].reshape(-1)).reshape(N,64)[:,:32] for k in range(K)]
ok1=np.arange(N)
J=[np.minimum(at+k,N-1) for k in range(K)]
row=[6.6,7.85,9.35,10.8,12.6,13.7]
def setup(tau):
    global Q,qx,acc
    Q=[cut(l,tau) for l in Lq]; qx=np.stack([(Q[k]*(Qt[k]==x[J[k]][:,None])).sum(1) for k in range(K)],1); acc=np.minimum(1,qx/pj)
def draws(seed):
    r=np.random.default_rng(seed); ok=r.random((N,K))<acc; ratio=np.where(ok,qx/np.stack([q.max(1) for q in Q],1),0.)
    for k in range(K):
        bad=np.nonzero(~ok[:,k])[0]; j=J[k][bad]; pq=np.zeros((len(bad),32))
        for a in range(64): pq+=(Qt[k][bad]==Pt[j,a][:,None])*P[j,a][:,None]
        res=np.maximum(Q[k][bad]-pq,0); s=res.sum(1); u=r.random(len(bad))*s; pick=(np.cumsum(res,1)<u[:,None]).sum(1).clip(0,31); ratio[bad,k]=Q[k][bad,pick]/Q[k][bad].max(1)
    return ok,ratio
def run(keep,more,D,seeds):
    tok=t=w=dr=0
    for s in range(seeds):
        ok,ratio=D[s]
        for tx in range(tid[-1]+1):
            i,e=first[tx],end[tx]-K
            while i<e:
                a=1.;n=0;p=0
                for k in range(K):
                    b=a*c[i,k]; p=k+1
                    if b<keep[min(k,1)]: break
                    n=k+1; a=b*ratio[i,k]
                    if a<more: break
                m=0
                while m<n and ok[i,m]: m+=1
                tok+=m+1; t+=row[n]+idle*max(p-max(n,1),0); w+=1; dr+=n; i+=m+1
    return 1e3*tok/t,tok/w,t/w,dr/w
for tau in (1e-3,.3,.5,.65,.8,.9,1.,1.15):
    setup(tau); v=valid
    print("tau %-5g overlap by depth "%tau+" ".join("%.3f"%acc[v[:,k],k].mean() for k in range(4)),end="; ",flush=True)
    D=[draws(s) for s in range(2)]; best=max(((run((f,kp),mo,D,1),(f,kp,mo)) for f in (0.,.2,.4) for kp in (.4,.5,.6) for mo in (.7,.8,.9)),key=lambda r:r[0][0])
    z=run(best[1][:2],best[1][2],D,2); print("best cuts",best[1],"%.1f t/s, %.3f tokens, %.2f ms, %.2f drafts"%z,flush=True)
