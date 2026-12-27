# NM113: today's drafts (the drafter's best token, kept with the model's probability of it) against drawn ones (kept with min(1, p / q)), replayed on a recording of sampled texts:
# qsim.py REC ROWMS   REC: records of nemo_run WM_QREC; ROWMS: ms of a window by rows, "a,b,c,..", and a pass that adds no row
import sys,numpy as np
W=3+128+5*129
raw=np.fromfile(sys.argv[1],np.uint32).reshape(-1,W)
ms=[float(v) for v in sys.argv[2].split(",")]; idle=float(sys.argv[3]) if len(sys.argv)>3 else .45
texts=[];last=None
for r in raw:
    if last is None or r[1]!=last+1: texts.append([])
    last=r[1]; texts[-1].append(r)
print(len(texts),"texts",len(raw),"positions")
MINP=.005
def cutdist(l,tok,t=1.):
    # as sample::dist: the tokens at least MINP times as likely as the first
    e=np.exp((l-l[0])/t); k=e>=MINP; e=e*k; return dict(zip(tok[k].tolist(),(e[k]/e.sum()).tolist()))
class Pos: pass
def load(t):
    out=[]
    for r in t:
        o=Pos(); o.x=int(r[0]); a=r[3:131].reshape(64,2); l=a[:,0].copy().view(np.float32).astype(np.float64); o.p=cutdist(l,a[:,1]); o.q=[]
        for k in range(5):
            b=r[131+129*k:131+129*(k+1)]; z=float(b[:1].copy().view(np.float32)[0]); c=b[1:].reshape(64,2); ql=c[:,0].copy().view(np.float32).astype(np.float64)
            o.q.append((np.exp(ql-z),c[:,1].astype(np.int64),ql))
        out.append(o)
    return out
T=[load(t) for t in texts]
# what the drafts are worth, by depth: the text's own token is the drafter's best; expected: p(best), overlap of p and q
for k in range(5):
    hit=[];pt=[];ov=[];ovc=[];c=[]
    for t in T:
        for i in range(len(t)-k):
            pr,tok,ql=t[i].q[k]; p=t[i+k].p; hit.append(int(tok[0])==t[i+k].x); pt.append(p.get(int(tok[0]),0.)); c.append(pr[0])
            ov.append(sum(min(a,p.get(int(b),0.)) for a,b in zip(pr,tok))); d=cutdist(ql,tok); ovc.append(sum(min(a,p.get(b,0.)) for b,a in d.items()))
    print("depth %d: text's token is the drafter's best %.3f; p(best) %.3f, drafter's own share of it %.3f; overlap %.3f, with the drafter's list cut too %.3f"%(k+1,np.mean(hit),np.mean(pt),np.mean(c),np.mean(ov),np.mean(ovc)))
rng=np.random.default_rng(1)
def replay(pol,texts,seeds=1):
    tok=t=w=0; rows=np.zeros(8)
    for s in range(seeds):
        for x in texts:
            i=0;n=len(x)
            while i<n-6:
                kept,drafts,passes=pol(x,i)
                tok+=kept+1; t+=ms[drafts]+idle*(passes-max(drafts,1)); w+=1; rows[drafts]+=1; i+=kept+1
    return 1e3*tok/t,tok/w,t/w,rows/w
def best(keep,more,most=5):
    def f(x,i):
        a=1.;n=0;p=0
        for k in range(most):
            p+=1; a*=x[i].q[k][0][0]
            if a<keep: break
            n=k+1
            if a<more: break
        k=0
        while k<n and int(x[i].q[k][1][0])==x[i+k].x: k+=1
        return k,n,p
    return f
def drawn(keep,more,most=5,temp=1.,cut=True,after=True):
    # keep: before the draw, by the drafter's own best share; more: after it, by that times the drawn token's share relative to the best
    def f(x,i):
        a=1.;n=0;p=0;ok=0;alive=True
        for k in range(most):
            p+=1; pr,tok,ql=x[i].q[k]; c=pr[0]
            if n>0 and a*c<keep or n==0 and c<keep*.0: break
            q=x[i].__dict__.setdefault("d%d_%g"%(k,temp),None) or cutdist(ql,tok,temp); x[i].__dict__["d%d_%g"%(k,temp)]=q
            y=x[i+k]; n=k+1
            if alive:
                px=y.p.get(y.x,1e-9); qx=q.get(y.x,0.)
                if rng.random()*px<qx: ok+=1; d=y.x
                else:
                    alive=False; r={b:max(0.,v-y.p.get(b,0.)) for b,v in q.items()}; s=sum(r.values()); u=rng.random()*s; d=None
                    for b,v in r.items():
                        u-=v
                        if u<=0 and v>0: d=b;break
                    if d is None: d=max(r,key=r.get)
            else: d=max(q,key=q.get)
            a*=max(c,0.) if not after else min(1.,q.get(d,0.)/max(q.values()))*c
            if a<more: break
        return ok,n,p
    return f
half=[T[::2],T[1::2]]
def show(name,pol,s=1): r=replay(pol,T,s); print("%-44s %.1f t/s, %.2f tokens, %.2f ms; drafts %s"%(name,*r[:3]," ".join("%.2f"%v for v in r[3][:6])))
show("no drafts",lambda x,i:(0,0,0)); show("best, cuts 0.4 / 0.9 (today)",best(.4,.9))
g=sorted(((replay(best(a,b),T)[0],a,b) for a in (.2,.25,.3,.35,.4,.45,.5,.55,.6) for b in (.5,.6,.7,.8,.9,.95) if b>=a),reverse=True); print("best token, best cuts:",[(round(v,1),a,b) for v,a,b in g[:5]])
for temp in (1.,.8,.6):
    g=sorted(((replay(drawn(a,b,temp=temp),T,2)[0],a,b) for a in (.1,.2,.3,.4,.5) for b in (.2,.3,.4,.5,.6,.7,.8,.9)),reverse=True); print("drawn at",temp,"best cuts:",[(round(v,1),a,b) for v,a,b in g[:5]])
