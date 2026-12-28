# copyq.py BIN MODEL OUT ROUNDS TOKENS [keys0 keys1 ...]: same prompts with each set of request keys in turn (there and back), one server
import os,subprocess,sys,time,json,collections
B,M,OUT,R,N=sys.argv[1:6]; R,N=int(R),int(N); arms=sys.argv[6:] or ["copy=0","copy=1"]
D="/nvme/strata-nemochonk/scratch/"; P=[l.split() for l in open(D+os.environ.get("PROMPTS","aqp.ids"))]
if os.environ.get("ONLY"): P=[p for p in P if p[0] in os.environ["ONLY"].split(",")]
env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64")
MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
p=subprocess.Popen([B,"--serve","--no-embed","--max-context",os.environ.get("CTX","65536"),"--vram-reserve-mib","700","--layer-split","auto",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(OUT+".err","w"),text=True,env=env)
while not (l:=p.stdout.readline()).startswith("READY"):
    if not l: print("engine gone"); sys.exit(1)
out=open(OUT,"w"); T=collections.defaultdict(list); same={}
def gen(keys,ids):
    p.stdin.write(f"GEN {N} {keys} {ids}\n"); p.stdin.flush(); t=[]
    while True:
        w=p.stdout.readline().split()
        if not w: print("engine gone"); sys.exit(1)
        if w[0]=="T": t.append(int(w[1]))
        elif w[0] in("ERR","ERROR"): print(" ".join(w)[:200])
        elif w[0]=="DONE": return t,int(w[1]),float(w[4]),int(w[6]),int(w[7]),float(w[3])
gen("temperature=0 "+arms[0],P[0][1])
for r in range(R):
    for n,ids in P:
        for s in (["temperature=0"]+(["temperature=1 top_k=20 top_p=0.95 seed=%d"%(5+r)] if os.environ.get("SAMPLED","1")=="1" else [])):
            for a in (arms if r%2==0 else arms[::-1]):
                t,m,ms,acc,dr,pms=gen(s+" "+a,ids); k=s.split()[0][12:]; T[(k,n,a)].append((m-1,ms,acc,dr))
                if k=="0": same.setdefault((n,"t"),t); same[(n,a)]=same.get((n,a),True) and t==same[(n,"t")]
                out.write(json.dumps([r,n,s,a,m,ms,acc,dr,pms,t])+"\n"); out.flush()
for k in sorted({x[0] for x in T}):
    print("temperature",k)
    for n in [x[0] for x in P]+["all"]:
        z=[]
        for a in arms:
            v=[y for x,w in T.items() if x[0]==k and x[2]==a and (n=="all" or x[1]==n) for y in w]
            z.append("%s %6.1f t/s (%3.0f %% of %d drafts)%s"%(a,1e3*sum(x[0] for x in v)/sum(x[1] for x in v),100*sum(x[2] for x in v)/max(1,sum(x[3] for x in v)),sum(x[3] for x in v),"" if k!="0" or n=="all" else " same" if same[(n,a)] else " OTHER TOKENS"))
        print("  %-12s"%n," | ".join(z))
p.stdin.write("QUIT\n"); p.stdin.close(); p.wait(30)
