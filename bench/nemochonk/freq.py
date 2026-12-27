# NM118: which tokens NemoChonk writes: counts over its own texts (QAD set, my generated ones), and how much of held-out writing a list of N tokens names
import numpy as np, pyarrow.parquet as pq, glob, random
V=262144; R=random.Random(3); cnt=np.zeros(V,np.int64); n=0
for f in sorted(glob.glob("/nvme/strata-nemochonk/train/qad/train-*.parquet")):
    p=pq.ParquetFile(f); gs=list(range(p.metadata.num_row_groups)); R.shuffle(gs)
    for g in gs[:len(gs)//3]:
        t=p.read_row_group(g,columns=["turns"]).column("turns").combine_chunks().values.field("completion_token_ids").values.to_numpy(zero_copy_only=False); cnt+=np.bincount(t,minlength=V); n+=len(t)
print("counted",n,"tokens;",int((cnt>0).sum()),"different ones"); np.save("/nvme/strata-nemochonk/scratch/freq-qad.npy",cnt)
order=np.argsort(-cnt,kind="stable"); rank=np.empty(V,np.int64); rank[order]=np.arange(V)
def texts():
    p=pq.ParquetFile("/nvme/strata-nemochonk/train/qad/heldout-00000-of-00001.parquet")
    for r in p.read(columns=["turns"]).to_pylist():
        t=r["turns"][-1]; yield "qad held out",np.array(t["prompt_token_ids"]),np.array(t["completion_token_ids"])
    for l in open("/nvme/strata-nemochonk/train/ids1.log"): k,i=l.split(" "); i=np.array(list(map(int,i.split(",")))); yield "my agents and chats",i[:int(k)],i[int(k):]
    for l in open("/nvme/strata-nemochonk/train/eval.seqs"):
        i=np.array(list(map(int,l.split()[1:]))); yield "the twelve texts",i[:0],i
S={}
for kind,a,b in texts():
    if not len(b): continue
    s=S.setdefault(kind,{}); s["n"]=s.get("n",0)+len(b)
    # tokens already in the text (prompt and what is written so far)
    al=np.concatenate([a,b]); first=np.full(V,1<<30); u,i=np.unique(al,return_index=True); first[u]=i; seen=first[b]<np.arange(len(a),len(al))
    s["first 65536"]=s.get("first 65536",0)+int((b>=65536).sum()); s["first 65536 + seen"]=s.get("first 65536 + seen",0)+int(((b>=65536)&~seen).sum())
    for N in (8192,12288,16384,24576,32768,49152,65536): m=rank[b]>=N; s[N]=s.get(N,0)+int(m.sum()); s[f"{N} + seen"]=s.get(f"{N} + seen",0)+int((m&~seen).sum())
for k,s in S.items(): print(k,s["n"],"tokens; not named (%):"); print("   "+"  ".join("%s: %.2f"%(x,100*v/s["n"]) for x,v in s.items() if x!="n"))
