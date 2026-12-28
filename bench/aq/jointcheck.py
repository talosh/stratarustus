# jointcheck.py BIN MODEL [TOKENS]: greedy replies beside greedy writing jobs give the tokens each gives alone (Qwen4; prompts of aqp.ids), with and without copied drafts; speeds beside
import os,queue,subprocess,sys,threading,time
B,M=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 400
D=os.environ.get("IDS","/nvme/strata-nemochonk/scratch/aqp.ids"); P=[(l.split()[0],l.split()[1]) for l in open(D)]
MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
# a job reads its prompt in chunks of its own, which rounds otherwise than a reply's reading: jobs are compared with the same job alone, always read in the same steps
env=dict(os.environ,WM_BG_RAMP="0",WM_BG_CHUNK="512",WM_BG_CHUNK_IDLE="512",WM_BG_CHUNK_FAR="512",CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64")
p=subprocess.Popen([B,"--serve","--no-embed","--max-context","65536","--vram-reserve-mib","700",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(os.environ.get("ERR","/dev/null"),"w"),text=True,env=env)
Q,J=queue.Queue(),queue.Queue()
def rd():
    for l in p.stdout:
        w=l.split()
        if w: (J if w[0][0]=="J" else Q).put(w)
    Q.put(["ERR","gone"]); J.put(["JERR","gone"])
threading.Thread(target=rd,daemon=True).start()
def send(x): p.stdin.write(x+"\n"); p.stdin.flush()
while Q.get(timeout=300)[0]!="READY": pass
def gen(ids,k):
    send("GEN %d temperature=0 %s %s"%(N,k,ids)); o=[]
    while True:
        w=Q.get(timeout=200)
        if w[0]=="T": o.append(int(w[1]))
        elif w[0]=="ERR": raise SystemExit(" ".join(w))
        elif w[0]=="DONE": return o,1e3*len(o)/float(w[4])
def job(i,ids,k): send("JOB j%d gen %d temperature=0 %s %s"%(i,N,k,ids))
def job_end():
    o=[]
    while True:
        w=J.get(timeout=200)
        if w[0]=="JT": o.append(int(w[2]))
        elif w[0]=="JERR": raise SystemExit(" ".join(w))
        elif w[0]=="JDONE": return o
def job_starts():
    while True:
        w=J.get(timeout=200)
        if w[0]=="JT": return int(w[2])
        if w[0]=="JERR": raise SystemExit(" ".join(w))
bad=n=0; i=0
for k in os.environ.get("KEYS","copy=0,copy=1").split(","):
    alone={a:gen(x,k) for a,x in P}
    wrote={}
    for a,x in P: i+=1; job(i,x,k); wrote[a]=job_end()
    for (a,x),(b,y) in zip(P,P[1:]+P[:1]):
        i+=1; job(i,y,k); first=job_starts(); r,v=gen(x,k); w=[first]+job_end(); ok=(r==alone[a][0],w==wrote[b],wrote[b]==alone[b][0]); bad+=2-sum(ok[:2]); n+=2
        print("%s %-12s beside %-12s reply %s, job as alone %s (job alone against a reply: %s) | %4.0f t/s alone, %4.0f beside"%(k,a,b,*("same" if z else "DIFFERENT" for z in ok),alone[a][1],v),flush=True)
send("JSTAT"); print(" ".join(J.get(timeout=9))[:300]); send("QUIT"); p.wait(60); print("ALL SAME" if bad==0 else "%d of %d DIFFERENT"%(bad,n))
