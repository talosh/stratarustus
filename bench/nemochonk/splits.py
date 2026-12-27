# every kernel's shared memory and which split of an SM's 96 KB it asks for (NM114): 64 KB of shared memory if the blocks an SM has threads for need more than 32 KB
import re,sys,subprocess
for f in sys.argv[1:]:
    t=open(f,errors="replace").read()
    shared={}; bounds={}
    # section headers: index offset size ES Align Type Flags Link Info Name
    for m in re.finditer(r"^\s+[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s+[0-9a-f]+\s+[0-9a-f]+\s+NOBITS\s.*\.nv\.shared\.(\S+)\s*$",t,re.M):
        shared[m.group(2)]=int(m.group(1),16)
    names=set(re.findall(r"^\s+[0-9a-f]+\s+[0-9a-f]+\s+[0-9a-f]+\s+.*\s\.text\.(\S+)\s*$",t,re.M))
    for m in re.finditer(r"^\.nv\.info\.(\S+)\s*\n(.*?)(?=^\.\S|\Z)",t,re.M|re.S):
        k=re.search(r"EIATTR_MAX_THREADS\s*\n\s*Format:\s*\S+\s*\n\s*Value:\s*(?:0x([0-9a-f]+))",m.group(2))
        if k: bounds[m.group(1)]=int(k.group(1),16)
    dem=subprocess.run(["c++filt"],input="\n".join(sorted(names)),capture_output=True,text=True).stdout.split("\n")
    print(f.split("/")[-1],len(names),"kernels")
    for n,d in zip(sorted(names),dem):
        s=shared.get(n,0); b=bounds.get(n)
        d=d.replace("(anonymous namespace)::","").replace("(int)","").replace("(bool)","").replace("void ","",1); d=re.sub(r"\(.*","",d) if not d.startswith("_Z") else d
        need=(1024//b*s) if b else None
        print("%-46s %5s threads %6d bytes  %s"%(d[:46],b,s,"?" if need is None else "%5.1f KB: %s"%(need/1024,"64" if need>32768 else "32")))
