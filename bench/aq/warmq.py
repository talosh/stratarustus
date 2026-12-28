# warmq.py BIN MODEL arms..: speed of a freshly started server whose n-gram table is not in memory (as after a reboot); arm = ENV=..; each start: table dropped, READY, WAIT s, 7 prompts
import json,os,subprocess,sys,time
B,M=sys.argv[1:3]; arms=sys.argv[3:]; D="/nvme/strata-nemochonk/scratch/"; P=[l.split() for l in open(D+"aqp.ids")]; W=float(os.environ.get("WAIT","15"))
MD="/nvme/stratarustus-data/models/"; ple=MD+"qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
for a in arms:
    f=os.open(ple,os.O_RDONLY); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED); os.close(f)
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=") for x in a.split(",")))
    t0=time.time(); err=open(D+"warmq.err","w+"); p=subprocess.Popen([B,"--serve","--no-embed","--max-context","65536",M,ple],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=env)
    while not p.stdout.readline().startswith("READY"): pass
    t1=time.time(); time.sleep(W); pr=dec=n=m=0; first=None
    for s in range(2):
        for name,ids in P:
            p.stdin.write("GEN 250 temperature=1 top_k=20 top_p=0.95 seed=%d copy=0 %s\n"%(40+s,ids)); p.stdin.flush()
            while True:
                w=p.stdout.readline().split()
                if w[0]=="ERR": sys.exit(" ".join(w))
                if w[0]=="DONE": break
            if s==0: pr+=float(w[3]); m+=len(ids.split(","))
            dec+=float(w[4]); n+=int(w[1])
            if s==0 and first is None: first=(float(w[3]),1e3*int(w[1])/float(w[4]))
    p.stdin.write("QUIT\n"); p.stdin.close(); p.wait(60); err.seek(0); note=[l.strip() for l in err if "[ple]" in l]
    print("%-16s ready after %.0f s | first request: prompt %.0f ms, reply %.0f t/s | all: prompts %.0f t/s, replies %.1f t/s | %s"%(a,t1-t0,*first,1e3*m/pr,1e3*n/dec," ".join(note)),flush=True)
