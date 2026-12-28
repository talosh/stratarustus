# jointq.py BIN MODEL ROUNDS REPLIES "ENV=.. ENV=.." ...: a sampled Qwen4 reply beside a job that writes, each setting a start of its own, there and back
import os,queue,re,subprocess,sys,tempfile,threading,time
B,M,R,K=sys.argv[1:5]; R,K=int(R),int(K); sets=sys.argv[5:]
S="/nvme/strata-nemochonk/scratch/"; ids=[int(x) for x in open(S+"q8L.ids").read().split(",")]
MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
FG,BG=int(os.environ.get("FG",10000)),int(os.environ.get("BG",8000)); KEYS="temperature=1.0 top_k=20 top_p=0.95"; res={s:[] for s in sets}
def run(s):
    Q,J=queue.Queue(),queue.Queue(); err=tempfile.TemporaryFile("w+")
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=") for x in s.split()))
    p=subprocess.Popen([B,"--serve","--no-embed","--max-context","65536","--vram-reserve-mib","700","--layer-split","auto",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=env,bufsize=1)
    def rd():
        for l in p.stdout:
            w=l.split()
            if w: (J if w[0][0]=="J" else Q).put((time.time(),w))
        Q.put((0,["ERR","gone"])); J.put((0,["JERR","gone"]))
    threading.Thread(target=rd,daemon=True).start()
    def send(x): p.stdin.write(x+"\n"); p.stdin.flush()
    while True:
        w=Q.get(timeout=300)[1]
        if w[0]=="READY": break
        if w[0]=="ERR": err.seek(0); raise SystemExit(err.read()[-2000:])
    def gen(x,n,seed):
        send("GEN %d %s seed=%d %s"%(n,KEYS,seed,",".join(map(str,x)))); o,at=[],[]
        while True:
            z,w=Q.get(timeout=200)
            if w[0]=="T": o.append(int(w[1])); at.append(z)
            elif w[0]=="ERR": err.seek(0); raise SystemExit(" ".join(w)+"\n"+err.read()[-2000:])
            elif w[0]=="DONE": return o,at,w
    cur=ids[:FG]; cur=cur+gen(cur,200,1)[0]; v=[]; alone=[]
    for i in range(K):
        P=cur+ids[FG+200*i:][:90]; o,at,d=gen(P,400,100+i); alone.append((len(at)-41)/(at[-1]-at[40]) if len(at)>150 else 0)
        a=len(ids)-BG-2500*i; send("JOB j%d gen 6000 %s seed=%d %s"%(i,KEYS,50+i,",".join(map(str,ids[a:a+BG])))); n=0
        while n<100:
            w=J.get(timeout=120)[1]
            if w[0] in("JERR","JDONE"): print("job:"," ".join(w)[:200]); break
            n+=w[0]=="JT"
        P=cur+ids[FG+200*i+100:][:90]; o,at,d=gen(P,400,200+i); cur=P+o; send("JSTOP j%d"%i); b=[]
        while True:
            z,w=J.get(timeout=60)
            if w[0]=="JT": b.append(z)
            if w[0] in("JDONE","JERR"): break
        if len(at)>150: t0,t1=at[40],at[-1]; v.append(((len(at)-41)/(t1-t0),sum(t0<z<=t1 for z in b)/(t1-t0)))
    send("JSTAT")
    try: st=" ".join(J.get(timeout=5)[1])
    except queue.Empty: st=""
    send("QUIT"); p.wait(30); res[s]+=v; print("%-28s alone %s | beside: reply %s, job %s t/s | %s"%(s," ".join("%.0f"%x for x in alone)," ".join("%.0f"%x[0] for x in v)," ".join("%.0f"%x[1] for x in v),re.sub(r".*(share=\S+).*(joint=\S+).*",r"\1 \2",st)),flush=True)
for i in range(R): [run(s) for s in (sets if i%2==0 else sets[::-1])]
for s,v in res.items(): print("== %-26s mean of %d: reply %.1f t/s, job %.1f t/s"%(s,len(v),*(sum(x[k] for x in v)/max(1,len(v)) for k in range(2))))
