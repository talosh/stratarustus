# ckback.py BIN TRUNK PLE "ENV=.. ENV=.." ...: a conversation whose last turn is asked again and again otherwise (each time back to a checkpoint), also right after replies of one token and of none; replies of every setting compared
import os,subprocess,sys,time,zlib
B,M,PLE=sys.argv[1:4]; t=[int(x) for x in open("/nvme/strata-nemochonk/scratch/q8L.ids").read().split(",")]; IM=248045; ref=None
for s in sys.argv[4:]:
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1,2",WM_Q8_PLANES="1",WM_GRAPH="1",LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64",**dict(x.split("=") for x in s.split()))
    p=subprocess.Popen([B,"--serve","--max-context","65536","--no-embed",M,PLE],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(os.environ.get("ERR","/dev/null"),"w"),text=True,env=env)
    while not p.stdout.readline().startswith("READY"): pass
    def gen(q,n):
        t0=time.perf_counter(); p.stdin.write(f"GEN {n}  {','.join(map(str,q))}\n"); p.stdin.flush(); o,res,first=[],0,0
        for l in p.stdout:
            w=l.split()
            if w[0]=="T": o.append(int(w[1])); first=first or time.perf_counter()-t0
            elif w[0]=="RESUME": res=int(w[1])
            elif w[0]=="ERR": sys.exit(l)
            elif w[0]=="DONE": return o,res,first*1e3
        sys.exit("engine ended")
    c=t[:9000]; out=[]; back=[]
    for k in range(5):
        c=c+[IM]+t[100:103]+t[20000+200*k:][:150]+[IM]+t[200:203]
        for n,extra in ((24,0),(1,7),(1,9),(24,0),(24,11)):
            q=c[:-4]+t[30000+100*k+extra:][:extra]+c[-4:]; o,r,ms=gen(q,n); out.append(o); back.append(len(q)-r)
        c=q+o
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(60); ref=ref or out
    print("%-24s %d of %d replies as in the first setting, crc %d; rows read again: %s"%(s,sum(a==b for a,b in zip(ref,out)),len(out),zlib.crc32(repr(out).encode()),back),flush=True)
