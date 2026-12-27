# the overlap's slope against automatic gradients, small numbers on the processor
import torch
torch.manual_seed(1); z=torch.randn(6,50,dtype=torch.float64)*3; z.requires_grad_(True); lp=torch.log_softmax(torch.randn(6,60,dtype=torch.float64)*3,-1)[:,:50]; p=lp.exp(); M=.005
q=torch.softmax(z,-1); pc=p*(p>=M*p.amax(-1,keepdim=True)); pc=pc/pc.sum(-1,keepdim=True); qc=q*(q>=M*q.amax(-1,keepdim=True)).detach(); qc=qc/qc.sum(-1,keepdim=True)
o=torch.minimum(pc,qc).sum(-1); kl=(p*(lp-torch.log_softmax(z,-1))).sum(-1); g,=torch.autograd.grad((-o+.1*kl).sum(),z)
with torch.no_grad(): e=(q*p.sum(-1,keepdim=True)-p)*.1; low=qc*(qc<pc); e-=low-qc*low.sum(-1,keepdim=True)
print("worst difference",float((e-g).abs().max()),"largest slope",float(g.abs().max()))
