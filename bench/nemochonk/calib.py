# NM120: a stopping rule with calibrated odds: small logistic models of the overlap (before the draw) and of a draft's odds (after it), from what the host sees; fitted on half of the texts, scored on the others: calib.py REC.bin
import sys,io,contextlib,numpy as np
from scipy.optimize import minimize
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); src=src[:src.index('show("no drafts"')]
rec=sys.argv[1]; most=5; g={}; sys.argv=["qsim",rec,"6.6,7.85,9.35,10.8,12.6,13.7",".45"]
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
T,cut,rng,R=g["T"],g["cutdist"],g["rng"],g["replay"]
lg=lambda v:np.log(max(v,1e-6))
for x in T:
    for i in range(len(x)-5):
        o=x[i]; o.c=[]
        for k in range(5):
            pr,tok,ql=o.q[k]; q=cut(ql,tok); v=np.fromiter(q.values(),float); m=v.max(); H=-(v*np.log(v)).sum(); s2=np.sort(v)[-2] if len(v)>1 else 0.
            ov=sum(min(a,x[i+k].p.get(b,0.)) for b,a in q.items())
            o.c.append((q,m,[1.,float(k>0),float(k>1),lg(m),H,m,m*m,s2],ov))
def feats(o,k,d):
    q,m,f,_=o.c[k]; return f+[lg(q[d]),q[d],lg(q[d]/m)]
def fit(texts):
    X1,Y1,X2,Y2,W2=[],[],[],[],[]
    for x in texts:
        for i in range(0,len(x)-5):
            for k in range(5):
                q,m,f,ov=x[i].c[k]; X1.append(f); Y1.append(ov); w=.55**k
                for d in sorted(q,key=q.get)[-4:]: X2.append(feats(x[i],k,d)); Y2.append(min(1.,x[i+k].p.get(d,0.)/q[d])); W2.append(q[d]*w)
    def lr(X,Y,W):
        X,Y,W=map(np.array,(X,Y,W)); W=W/W.sum()
        def f(b):
            z=X@b; p=1/(1+np.exp(-z)); return (W*(np.logaddexp(0,z)-Y*z)).sum()+1e-5*b@b, X.T@(W*(p-Y))+2e-5*b
        return minimize(f,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B").x
    return lr(X1,Y1,np.ones(len(Y1))),lr(X2,Y2,W2)
sg=lambda z:1/(1+np.exp(-z))
def rule(b,thr,thr2):
    def f(x,i):
        n=p=ok=0; alive=True; a=1.
        for k in range(most):
            q,m,ft,ov=x[i].c[k]; y=x[i+k]; p+=1
            if k>0 and a*sg(np.dot(b[0],ft))<thr: break
            n=k+1; px=y.p.get(y.x,1e-9); qx=q.get(y.x,0.); d=None
            if alive:
                if rng.random()*px<qx: ok+=1; d=y.x
                else:
                    alive=False; r={z:max(0.,v-y.p.get(z,0.)) for z,v in q.items()}; z=list(r); w=np.array([r[c] for c in z]); d=z[rng.choice(len(z),p=w/w.sum())]
            else: d=max(q,key=q.get)
            a*=sg(np.dot(b[1],feats(x[i],k,d)))
            if a<thr2: break
        return ok,n,p
    return f
H=[T[::2],T[1::2]]; tot={}
G=[(k,m) for k in (.15,.25,.35) for m in (.35,.45,.55,.65)]; G0=[(k,m) for k in (.15,.25,.35,.45) for m in (.5,.6,.7,.8)]
for z in (0,1):
    b=fit(H[z]); k=max(G,key=lambda k:R(rule(b,*k),H[z],1)[0]); k0=max(G0,key=lambda k:R(g["drawn"](*k,most=5),H[z],1)[0])
    a,c,s=R(rule(b,*k),H[1-z],4),R(g["drawn"](*k0,most=5),H[1-z],4),R(g["drawn"](.25,.7,most=4),H[1-z],4); print("scored on the other half: service %.1f, tuned cuts %.1f %s, calibrated %.1f %s t/s"%(s[0],c[0],k0,a[0],k),flush=True)
