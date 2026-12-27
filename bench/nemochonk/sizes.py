# where the main matrices' bytes are: by part, from the model file's tensor list
import struct,sys,glob,collections,re
def rd(f,fmt): return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))
def s(f): n,=rd(f,"Q"); return f.read(n).decode("utf8","replace")
def skip(f,t):
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t==8: s(f)
    elif t==9:
        et,=rd(f,"I"); n,=rd(f,"Q")
        if et==8:
            for _ in range(n): s(f)
        else: f.seek(sz[et]*n,1)
    else: f.seek(sz[t],1)
T=[]
for p in sorted(glob.glob("/nvme/strata-nemochonk/models/unsloth-q8kxl/*.gguf")):
    with open(p,"rb") as f:
        assert f.read(4)==b"GGUF"; v,nt,nk=rd(f,"IQQ")
        for _ in range(nk): s(f); t,=rd(f,"I"); skip(f,t)
        for _ in range(nt):
            n=s(f); d,=rd(f,"I"); dims=rd(f,"%dQ"%d); ty,off=rd(f,"IQ"); T.append((p.split("/")[-1][:12],n,dims,ty))
g=collections.OrderedDict()
for p,n,d,ty in T:
    k=(p[:3],re.sub(r"\d+","N",n),d,ty); g[k]=g.get(k,0)+1
tot=0
for (p,n,d,ty),c in g.items():
    e=1
    for x in d: e*=x
    if len(d)>=2 and e*c>2e6: print(f"{p} {n:44s} {str(d):22s} type {ty:3d} x{c:3d}  {e*c/1e6:9.1f} M values")
