import numpy as np
V=248320; ids=np.array([int(x) for x in open("q8k.ids").read().split(",")])
def load(n):
    r=np.memmap(f"kl/{n}/logits.bin",np.uint8,"r").reshape(-1,24+4*V); h=np.frombuffer(r[0,:24].tobytes(),np.uint32); h1=np.frombuffer(r[-1,:24].tobytes(),np.uint32)
    return r,h,h1
L={n:load(n) for n in("q8exact","q8","q8tc","q8x2f","q8x2","q6","q6exact")}
print("header",L["q8"][1],L["q8"][2])
def lp(n,i):
    x=np.frombuffer(L[n][0][i,24:].tobytes(),np.float32).astype(np.float64); x-=x.max(); return x-np.log(np.exp(x).sum())
N=len(L["q8"][0]); S={}
for i in range(N):
    P={n:lp(n,i) for n in L}; a=P["q8exact"]; p=np.exp(a); nxt=ids[len(ids)-N+i] if i<N else 0
    for n in P:
        s=S.setdefault(n,[[],[],[]]); s[0].append(float((p*(a-P[n])).sum())); s[1].append(P[n].argmax()==a.argmax())
        s[2].append(-P[n][ids[len(ids)-N+i]])
print(f"{N} positions, against the exact full-Q8 calculation")
for n,(k,t,nl) in S.items(): k=np.array(k); print(f"{n:8s} KL mean {k.mean():.3e} (se {k.std()/N**.5:.1e}) median {np.median(k):.2e} max {k.max():.2e} | top-1 same {100*np.mean(t):.1f} % | NLL of the text {np.mean(nl):.4f}")
