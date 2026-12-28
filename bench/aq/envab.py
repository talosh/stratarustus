# envab.py BIN MODEL ROUNDS TOKENS ENV=a ENV=b : replies on a long conversation, one server load per arm (a b b a ..): reply speed, windows, same tokens
import json,os,subprocess,sys,collections
B,M,R,N,*arms=sys.argv[1:]; R,N=int(R),int(N); D="/nvme/strata-nemochonk/scratch/"; MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
pre=open(D+"q8L.ids").read().strip().split(",")[:int(os.environ.get("BASE",26000))]; P=[l.split() for l in open(D+"aqp.ids")]; P=[p for p in P if p[0] in os.environ.get("ONLY","edit-heapq,edit-ab,edit-copyrs,json-fix,explain").split(",")]
T=collections.defaultdict(list); ref={}; same=collections.Counter()
def load(arm):
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=",1) for x in arm.split(",")))
    p=subprocess.Popen([B,"--serve","--no-embed","--max-context","65536",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(os.environ.get("ERR","/dev/null"),"w"),text=True,bufsize=1,env=env)
    while not (l:=p.stdout.readline()).startswith("READY"):
        if not l: sys.exit("engine gone")
    return p
for i in range(2*R):
    arm=arms[(i+1)//2%2]; p=load(arm)
    for pas in range(2):   # the first pass warms the graphs of every window size and is not counted
        for n,ids in P:
            for k in ("temperature=0","temperature=1 top_k=20 top_p=0.95 seed=5"):
                p.stdin.write(f"GEN {N} {k} {','.join(pre)},{ids}\n"); p.stdin.flush(); t=[]
                while True:
                    w=p.stdout.readline().split()
                    if not w: sys.exit("engine gone")
                    if w[0]=="T": t.append(int(w[1]))
                    elif w[0]=="DONE": break
                    elif w[0]=="ERR": sys.exit(" ".join(w))
                same[(arm,ref.setdefault((n,k),t)==t)]+=1
                if pas: T[(arm,k[:13],n)].append((int(w[1])-1,float(w[4])))
    p.stdin.write("QUIT\n"); p.stdin.close(); p.wait(60)
print("same tokens:",dict(same))
for k in ("temperature=0","temperature=1"):
    for n in [p[0] for p in P]+["all"]:
        o=[]
        for a in arms:
            v=[y for x,w in T.items() if x[0]==a and x[1]==k and (n=="all" or x[2]==n) for y in w]; o.append(1e3*sum(x[0] for x in v)/sum(x[1] for x in v))
        print(f"{k} {n:12} "+" | ".join(f"{a} {x:6.1f} t/s" for a,x in zip(arms,o))+f" | {100*(o[1]/o[0]-1):+.2f} %")
