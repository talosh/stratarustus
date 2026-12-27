# NM118: the order of tokens for the drafter's output layer: u32 [262144], likeliest first: half the model's own public samples, .3 my agents and chats, .2 source files and documents
import numpy as np
V=262144; T="/nvme/strata-nemochonk/train/"; qad=np.load("/nvme/strata-nemochonk/scratch/freq-qad.npy").astype(float); own=np.zeros(V); pub=np.zeros(V)
for l in open(T+"ids1.log"): k,i=l.split(" "); own+=np.bincount(np.array(list(map(int,i.split(",")))[int(k):]),minlength=V)
for f in ("pub1","pub2","pub3"):
    for l in open(T+f+".seqs"): pub+=np.bincount(np.array(list(map(int,l.split()[1:]))),minlength=V)
f=.5*qad/qad.sum()+.3*own/own.sum()+.2*pub/pub.sum()+1e-12/(1+np.arange(V)); o=np.argsort(-f,kind="stable").astype(np.uint32); o.tofile("/nvme/strata-nemochonk/scratch/order.u32"); print(o[:20],len(set(o.tolist())))
