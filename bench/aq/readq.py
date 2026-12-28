# readq.py BIN MODEL ROUNDS K "ENV=.. ENV=.." ...: Qwen4 beside a job that reads a prompt: first token (alone, beside), a reply's speed and longest gap, the job's own time, alone and beside; each setting a start of its own, there and back
import os,queue,re,subprocess,sys,tempfile,threading,time
B,M,R,K=sys.argv[1:5]; R,K=int(R),int(K); sets=sys.argv[5:]; mid=lambda v: sorted(v)[len(v)//2] if v else 0
S="/nvme/strata-nemochonk/scratch/"; ids=[int(x) for x in open(S+"q8L.ids").read().split(",")]; IM=248045
MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
JOB=int(os.environ.get("JOB",24000)); KEYS="temperature=1.0 top_k=20 top_p=0.95"; res={s:[[],[],[],[],[],[]] for s in sets}
def run(s):
    Q,J=queue.Queue(),queue.Queue(); err=open(os.environ.get("ERR","/dev/null"),"w+")
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=") for x in s.split()))
    p=subprocess.Popen([B,"--serve","--no-embed","--max-context","65536","--vram-reserve-mib","700","--layer-split","auto",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=env,bufsize=1)
    def rd():
        for l in p.stdout:
            w=l.split()
            if w: (J if w[0][0]=="J" else Q).put((time.time(),w))
        Q.put((0,["ERR","gone"])); J.put((0,["JERR","gone"]))
    threading.Thread(target=rd,daemon=True).start()
    def send(x): p.stdin.write(x+"\n"); p.stdin.flush()
    while Q.get(timeout=300)[1][0]!="READY": pass
    def gen(x,n,seed,at_tok=0,job=None):
        t=time.time(); send("GEN %d %s seed=%d %s"%(n,KEYS,seed,",".join(map(str,x)))); o,at=[],[]
        while True:
            z,w=Q.get(timeout=200)
            if w[0]=="T":
                o.append(int(w[1])); at.append(z)
                if job and len(o)==at_tok: send(job)
            elif w[0]=="ERR": raise SystemExit(" ".join(w))
            elif w[0]=="DONE": return o,at,t
    def jend():
        while True:
            z,w=J.get(timeout=100)
            if w[0]=="JERR": print("job:"," ".join(w)[:200])
            if w[0] in("JDONE","JERR"): return z,w
    off=[0]
    def text(n): off[0]=(off[0]+1777)%(len(ids)-JOB-1); return ids[off[0]:off[0]+n]
    cur=ids[:12000]; cur=cur+gen(cur,60,1)[0]; v=[[],[],[],[],[],[]]
    for i in range(K):
        for beside in (0,1):
            if beside: send("JOB r%d prefill %s"%(i,",".join(map(str,text(JOB))))); time.sleep(.7+.037*i)
            P=cur+[IM]+text(90)+[IM]+ids[100:103]; o,at,t=gen(P,40,10+i); cur=P+o; v[beside].append(1e3*(at[0]-t))
            if beside: send("JSTOP r%d"%i); jend()
            time.sleep(.4)
        P=cur+[IM]+text(90)+[IM]+ids[100:103]; job="JOB s%d prefill %s"%(i,",".join(map(str,text(JOB)))); o,at,t=gen(P,900,30+i,60,job); z,w=jend(); cur=P+o
        a=[x for x in at if at[59]<x<=min(z,at[-1])]
        if len(a)>50: v[2].append((len(a)-1)/(a[-1]-a[0])); v[3].append(1e3*max(y-x for x,y in zip(a,a[1:]))); v[4].append(z-at[59])
        send("JOB u%d prefill %s"%(i,",".join(map(str,text(JOB))))); t=time.time(); z,w=jend(); v[5].append(z-t)
    send("QUIT"); p.wait(30)
    for x,y in zip(res[s],v): x+=y
def show(s,v): print("%-44s first token alone %4.0f ms, beside %4.0f (longest %4.0f) | reply beside %5.1f t/s, gap %4.0f ms, job %.2f s | job alone %.2f s"%(s,mid(v[0]),mid(v[1]),max(v[1]),sum(v[2])/max(1,len(v[2])),mid(v[3]),mid(v[4]),mid(v[5])),flush=True)
for i in range(R): [run(s) for s in (sets if i%2==0 else sets[::-1])]
for s,v in res.items(): show(s,v)
