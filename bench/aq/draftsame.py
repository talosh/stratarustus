# draftsame.py BIN MODEL ENV=a ENV=b: drafts made and kept, reply by reply, right behind prompts of 400 to 2,800 tokens; equal counts = the drafter saw the same streams
import os,subprocess,sys
B,M,*arms=sys.argv[1:]; D="/nvme/strata-nemochonk/scratch/"; ple="/nvme/stratarustus-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
P=[l.split() for l in open(D+"aqp.ids")]; P=[(n,i.split(",")) for n,i in P if len(i.split(","))>1000]; res=[]
for arm in arms:
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=",1) for x in arm.split(",")))
    p=subprocess.Popen([B,"--serve","--no-embed","--max-context","16384",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=env); r=[]
    while not (l:=p.stdout.readline()).startswith("READY"):
        if not l: sys.exit("engine gone")
    for n,ids in P:
        for cut in (0,1300,2000):   # also prompts without their beginning, so that other lengths and halves come up
            for k in ("temperature=0 copy=0","temperature=1 top_k=20 top_p=0.95 seed=7 copy=0"):
                p.stdin.write(f"GEN 96 {k} {','.join(ids[cut:])}\n"); p.stdin.flush(); t=[]
                while True:
                    w=p.stdout.readline().split()
                    if not w: sys.exit("engine gone")
                    if w[0]=="T": t.append(int(w[1]))
                    elif w[0]=="DONE": r.append((n,len(ids)-cut,int(w[6]),int(w[7]),t)); break
                    elif w[0]=="ERR": sys.exit(" ".join(w))
    p.stdin.write("QUIT\n"); p.stdin.close(); p.wait(60); res.append(r)
a,b=res; print(f"{len(a)} replies: tokens the same {sum(x[4]==y[4] for x,y in zip(a,b))}, drafts made and kept the same {sum(x[2:4]==y[2:4] for x,y in zip(a,b))}; kept {sum(x[2] for x in a)} of {sum(x[3] for x in a)} against {sum(x[2] for x in b)} of {sum(x[3] for x in b)}; lengths {sorted({x[1] for x in a})}")
