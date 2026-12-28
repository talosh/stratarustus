# kldocs.py OUTDIR DOCS TAIL REF name...: KL to REF, per text and paired against the second name
import sys,numpy as np
O,ND,K,ref,*names=sys.argv[1:]; ND,K=int(ND),int(K); V=248320
ids=np.array([int(x) for x in open(f"docs{ND}.ids").read().split(",")]); D=len(ids)//ND
L={n:np.memmap(f"{O}/{n}/logits.bin",np.uint8,"r").reshape(-1,24+4*V) for n in [ref]+names}
def lp(n,i):
    x=np.frombuffer(L[n][i,24:].tobytes(),np.float32).astype(np.float64); x-=x.max(); return x-np.log(np.exp(x).sum())
kl={n:np.zeros((ND,K)) for n in names}; t1={n:np.zeros((ND,K)) for n in names}; nll={n:np.zeros((ND,K)) for n in [ref]+names}
for d in range(ND):
    for j in range(K):
        i=d*K+j; nx=ids[d*D+D-K+j]; a=lp(ref,i); p=np.exp(a); nll[ref][d,j]=-a[nx]
        for n in names: b=lp(n,i); kl[n][d,j]=(p*(a-b)).sum(); t1[n][d,j]=a.argmax()==b.argmax(); nll[n][d,j]=-b[nx]
print(f"{ND} texts x {K} positions against {ref}; NLL of {ref} {nll[ref].mean():.4f}")
for n in names:
    m=kl[n].mean(1); print(f"{n:10s} KL {m.mean():.3e} +- {m.std(ddof=1)/ND**.5:.1e} (median of texts {np.median(m):.2e}, trimmed {np.sort(m)[2:-2].mean():.2e}) | top-1 {100*t1[n].mean():.2f} % | NLL {nll[n].mean():.4f}")
for n in names[1:]:
    q=kl[n].mean(1)-kl[names[0]].mean(1); print(f"  {n} - {names[0]}: KL {q.mean():+.2e} +- {q.std(ddof=1)/ND**.5:.1e}, better on {(q<0).sum()} of {ND} texts")
