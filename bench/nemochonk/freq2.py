# NM118: the list from several sources, tested on texts that did not count: half of my conversations, the twelve texts, QAD's held-out part
import numpy as np, pyarrow.parquet as pq, glob, os
V=262144; T="/nvme/strata-nemochonk/train/"; qad=np.load("/nvme/strata-nemochonk/scratch/freq-qad.npy").astype(float)
own=[(np.array(list(map(int,i.split(",")))),int(k)) for k,i in (l.split(" ") for l in open(T+"ids1.log"))]; half=len(own)//2
c1=np.bincount(np.concatenate([i[k:] for i,k in own[:half]]),minlength=V).astype(float); c1p=np.bincount(np.concatenate([i[:k] for i,k in own[:half]]),minlength=V).astype(float)
pub=np.zeros(V)
for f in ("pub1","pub2","pub3"):
    for l in open(T+f+".seqs"): pub+=np.bincount(np.array(list(map(int,l.split()[1:]))),minlength=V)
print("own",int(c1.sum()),"public files",int(pub.sum()),"tokens")
def tests():
    for i,k in own[half:]: yield "my conversations, other half",i[:k],i[k:]
    for l in open(T+"eval.seqs"): i=np.array(list(map(int,l.split()[1:]))); yield "the twelve texts",i[:0],i
    for r in pq.ParquetFile(T+"qad/heldout-00000-of-00001.parquet").read(columns=["turns"]).to_pylist(): t=r["turns"][-1]; yield "qad held out",np.array(t["prompt_token_ids"]),np.array(t["completion_token_ids"])
data=[]
for kind,a,b in tests():
    if len(b)==0: continue
    al=np.concatenate([a,b]); first=np.full(V,1<<30); u,i=np.unique(al,return_index=True); first[u]=i; data.append((kind,b,first[b]<np.arange(len(a),len(al))))
nz=lambda x:x/x.sum(); mixes={"qad":nz(qad),"qad .7 own .3":.7*nz(qad)+.3*nz(c1),"qad .5 own .3 files .2":.5*nz(qad)+.3*nz(c1)+.2*nz(pub),"qad .4 own .2 files .4":.4*nz(qad)+.2*nz(c1)+.4*nz(pub)}
print("tokens written that a list does not name, in %, those already in the text aside")
for name,f in mixes.items():
    f=f+1e-12/(1+np.arange(V)); order=np.argsort(-f,kind="stable"); rank=np.empty(V,np.int64); rank[order]=np.arange(V)
    for N in (16384,24576,32768,49152,65536):
        o={}
        for kind,b,seen in data: z=o.setdefault(kind,[0,0]); z[0]+=int(((rank[b]>=N)&~seen).sum()); z[1]+=len(b)
        print("%-24s %6d  "%(name,N)+"  ".join("%s %.2f"%(k,100*z[0]/z[1]) for k,z in o.items()))
o={}
for kind,b,seen in data: z=o.setdefault(kind,[0,0]); z[0]+=int(((b>=65536)&~seen).sum()); z[1]+=len(b)
print("%-24s %6d  "%("today: the first ids",65536)+"  ".join("%s %.2f"%(k,100*z[0]/z[1]) for k,z in o.items()))
