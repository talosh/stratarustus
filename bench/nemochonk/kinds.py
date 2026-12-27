# what physical memory holds, per region (root): /proc/kpageflags by kind
import numpy as np
R=[(0,2),(2,4),(4,20),(20,36),(36,52),(52,68),(68,84),(84,98),(98,100)]
f=open("/proc/kpageflags","rb",buffering=0)
def rd(a,b):
    f.seek(a*8); return np.frombuffer(f.read((b-a)*8),dtype=np.uint64)
bit=lambda v,i:(v>>np.uint64(i))&np.uint64(1)>0
print("%8s %7s %7s %7s %7s %7s %7s %7s %7s"%("GB","free","shm","anon","file","slab","thp","none","other"))
T=np.zeros(8)
for a,b in R:
    v=np.concatenate([rd(g<<18,(g+1)<<18) for g in range(a,b)] or [np.zeros(0,np.uint64)])
    if len(v)==0: continue
    free=bit(v,10); anon=bit(v,12)&~free; sb=bit(v,14)&~anon&~free; lru=bit(v,5); file=lru&~anon&~sb&~free; slab=bit(v,7)&~free; thp=bit(v,22)&anon; none=bit(v,20)|bit(v,32)
    other=~(free|anon|sb|file|slab|none)
    r=[x.sum()*4096/2**30 for x in (free,sb,anon,file,slab,thp,none,other)]; T+=r
    print("%3d-%3d  "%(a,b)+" ".join("%7.2f"%x for x in r))
print("   all   "+" ".join("%7.2f"%x for x in T))
