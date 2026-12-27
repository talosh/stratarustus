# how much a perfect stopping rule could bring: drafts drawn as today, but stopped by what a rule may know: oracle.py REC.bin [MAX]
import sys,io,contextlib,numpy as np
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); src=src[:src.index('show("no drafts"')]
rec=sys.argv[1]; most=int(sys.argv[2]) if len(sys.argv)>2 else 5; g={}; sys.argv=["qsim",rec,"6.6,7.85,9.35,10.8,12.6,13.7",".45"]
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
T,ms,idle,cut,rng=g["T"],g["ms"],g["idle"],g["cutdist"],g["rng"]
def rule(kind,thr,thr2):
    # marginal rule: go on while P(all drafts so far are kept) * P(next one is kept) is worth thr; the probabilities from the drafter alone, or true ones (overlap; p/q)
    def f(x,i):
        n=p=ok=0; alive=True; a=1.
        for k in range(most):
            pr,tok,ql=x[i].q[k]; y=x[i+k]; q=y.__dict__.setdefault("c%d"%k,None) if False else cut(ql,tok); p+=1
            ov=sum(min(v,y.p.get(b,0.)) for b,v in q.items()) if kind=="true" else max(q.values())
            if k>0 and a*ov<thr: break
            n=k+1; px=y.p.get(y.x,1e-9); qx=q.get(y.x,0.)
            if alive:
                if rng.random()*px<qx: ok+=1; d=y.x
                else:
                    alive=False; r={b:max(0.,v-y.p.get(b,0.)) for b,v in q.items()}; b=list(r); w=np.array([r[z] for z in b]); d=b[rng.choice(len(b),p=w/w.sum())]
            else: d=max(q,key=q.get)
            a*=min(1.,y.p.get(d,0.)/q[d]) if kind=="true" else q[d]/max(q.values())*pr[0]
            if a<thr2: break
        return ok,n,p
    return f
R=g["replay"]
b=max((R(g["drawn"](k,m,most=most),T,2)[0],k,m) for k in (.15,.25,.35,.45) for m in (.4,.5,.6,.7,.8)); print("today's rule, best cuts: %.1f t/s at %g/%g"%b,flush=True)
b=max((R(rule("true",k,m),T,1)[0],k,m) for k in (.15,.25,.35,.45) for m in (.3,.45,.6)); print("knowing the true odds: %.1f t/s at %g/%g"%b)
