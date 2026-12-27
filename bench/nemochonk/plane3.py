# NM121: how good a first look at the output layer with 2 (3, 4) bits a weight is: error in standard deviations of what is dropped, and how many tokens stay candidates for the 64 largest
import sys,numpy as np,torch
sys.path.insert(0,"/nvme/strata-nemochonk/train"); import drafter as d
dev="cuda:0"; torch.set_grad_enabled(False); w=d.Files(d.TRUNK).get("output.weight").float().to(dev); V=w.shape[0]
g=w.view(V,96,32); top=g.abs().amax(-1)
def up8(v): e=torch.floor(torch.log2(v.clamp_min(1e-30))); m=v/2**e; return torch.ceil(m*8)/8*2**e
s=up8(top/127); best=None
for k in range(4):
    e=torch.floor(torch.log2(s)); m=s/2**e; sk=(m-k/8)*2**e; sk=torch.where(m-k/8<1,(2*m-1-(k-1)/8*1)*2**(e-1),sk) if k else s
    q=(g/sk[...,None]).round().clamp(-128,127); er=((q*sk[...,None]-g)**2).sum(-1)
    if best is None: best=[er,sk.clone(),q.to(torch.int8)]
    else: b=er<best[0]; best[0][b]=er[b]; best[1][b]=sk[b]; best[2][b]=q[b].to(torch.int8)
s,q=best[1],best[2]; del best,g; torch.cuda.empty_cache()
rng=np.random.default_rng(1); H=[]
for f,n in (("eval",500),("qheld",500),("gen1",500)):
    h=np.memmap(f"/nvme/strata-nemochonk/train/{f}.h",np.uint16,"r").reshape(-1,3072); i=np.sort(rng.choice(len(h),n,replace=False)); H.append((h[i].astype(np.uint32)<<16).view(np.float32))
H=torch.from_numpy(np.concatenate(H)).to(dev); G2=(H.view(-1,96,32)**2).sum(-1); y=torch.cat([torch.nn.functional.linear(H.half(),(q[i:i+16384].float()*s[i:i+16384,:,None]).view(-1,3072).half()) for i in range(0,V,16384)],1).float(); del w; torch.cuda.empty_cache()
for bits in (4,3,2):
    st=2**(8-bits); A_=lambda i:torch.div(q[i:i+16384].int()+128,st,rounding_mode="floor").float()*st+(st-1)/2-128
    num=den=rr=0.
    for i in range(0,V,16384): A,Q=A_(i),q[i:i+16384].float(); num+=float((A*Q).double().sum()); den+=float((A*A).double().sum())
    c=num/den
    for i in range(0,V,16384): rr+=float(((c*A_(i)-q[i:i+16384].float())**2).double().sum())
    var=rr/q.numel(); 
    z=torch.cat([torch.nn.functional.linear(H.half(),(c*A_(i)*s[i:i+16384,:,None]).view(-1,3072).half()) for i in range(0,V,16384)],1).float(); sg=torch.sqrt(var*torch.nn.functional.linear(G2,s**2)); e=(z-y)/sg; mean=e.mean(); out=[]
    for S in (10,8,7):
        n=[]
        for half in (slice(0,V//2),slice(V//2,V)):
            lo=(z-S*sg)[:,half]; bar=torch.maximum(lo.topk(64,-1).values[:,-1],lo.amax(-1)-5.3)[:,None]; hi=(z+S*sg)[:,half].clone() if False else None; n.append((z[:,half]+S*sg[:,half]>=bar).sum(-1).float())
        n=torch.stack(n).max(0).values; out.append("%d dev: median %.0f, mean %.0f, 90%% %.0f, 99%% %.0f"%(S,n.median(),n.mean(),n.quantile(.9),n.quantile(.99)))
    print(f"{bits} bits: factor {c:.4f}, variance {var:.1f}; one deviation {float(sg.mean()):.4f} logits; error mean {float(mean):+.3f}, rms {float(e.square().mean().sqrt()):.3f}, worst {float(e.abs().max()):.2f} deviations of {e.numel()/1e9:.1f}e9; candidates {'; '.join(out)}",flush=True); del z,sg,e
