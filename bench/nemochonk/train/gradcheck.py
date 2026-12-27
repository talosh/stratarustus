# the hand-written ways back (experts, output layer) against differences, on the small card
import sys,torch,torch.utils.checkpoint; sys.path.insert(0,"/nvme/strata-nemochonk/train")
import drafter as d, numpy as np
dev="cuda:0"; f=d.Files([d.MTP]); bank=d.Bank(f,dev,half=False,slice=32); torch.manual_seed(1)
N=24; x=torch.randn(N,768,device=dev)*.5; sel=torch.stack([torch.randperm(24,device=dev)[:10]*21 for _ in range(N)]); w=torch.rand(N,10,device=dev); G=torch.randn(N,768,device=dev)
# plain: every expert as it is
C={}
def plain(x,w):
    y=torch.zeros(N,768,device=dev)
    for r in range(N):
        for t in range(10):
            e=int(sel[r,t]); a,b=C.setdefault(e,None) or C.__setitem__(e,(bank.w1(int(bank.place[e]),int(bank.place[e])+1)[0].float(),bank.w2(int(bank.place[e]),int(bank.place[e])+1)[0].float())) or C[e]; y[r]+=w[r,t]*(d.relu2(x[r]@a.T)@b.T)
    return y
x1,w1=x.clone().requires_grad_(),w.clone().requires_grad_(); y=d.Experts.apply(x1.half(),w1,sel,bank); (y*G).sum().backward()
x2,w2=x.clone().requires_grad_(),w.clone().requires_grad_(); y2=plain(x2,w2); (y2*G).sum().backward()
r=lambda a,b: float((a-b).norm()/b.norm()); print("experts: values off by %.1e, slope of x %.1e, of the weights %.1e"%(r(y,y2),r(x1.grad,x2.grad),r(w1.grad,w2.grad)))
t=d.Files(d.TRUNK); hd=d.Head(t,dev,whole=False); T=64; H=torch.randn(1,T,3072,device=dev)*.7; hs=[(torch.randn(1,T-1-k,3072,device=dev)*.7) for k in range(3)]; tok=torch.randint(0,65536,(1,T),device=dev); want=torch.ones(1,T,dtype=torch.bool,device=dev)
g,st,ov=d.losses(hd,hs,H,tok,want)
# the same through autograd in f32 (weights as constants)
W=hd.w[:hd.n].float(); hh=[h.clone().requires_grad_() for h in hs]; P=torch.softmax(H[0].float()@W.T,-1); tot=0
for k in range(3):
    for j in range(1+k,T-1):
        i=j-1-k; q=torch.log_softmax(W@hh[k][0,i],-1); w=1.
        for m in range(k): w*=float(torch.minimum(P[i+1+m],torch.softmax(W@hs[m][0,i],-1)).sum())
        tot=tot+w*(P[j]*(P[j].log()-q)).sum()
tot.backward(); print("loss %.4f / %.4f"%(float(st[:,1].sum()),float(tot))," slopes off by"," ".join("%.1e"%r(g[k],hh[k].grad) for k in range(3)))
