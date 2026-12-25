import struct,glob,time,numpy as np
T={0:4,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def hdr(p):
    f=open(p,"rb"); f.read(8); n,k=struct.unpack("<QQ",f.read(16))
    def s(): return f.read(struct.unpack("<Q",f.read(8))[0])
    def val(t):
        if t==8: s()
        elif t==9:
            e,c=struct.unpack("<IQ",f.read(12))
            if e==8:
                for _ in range(c): s()
            else: f.seek(T[e]*c,1)
        else: f.seek(T[t],1)
    for _ in range(k): s(); val(struct.unpack("<I",f.read(4))[0])
    out=[]
    for _ in range(n):
        nm=s().decode(); d=struct.unpack("<I",f.read(4))[0]; dim=struct.unpack(f"<{d}Q",f.read(8*d)); ty,off=struct.unpack("<IQ",f.read(12)); out.append((nm,dim,ty,off))
    return out,(f.tell()+31)//32*32
for p in sorted(glob.glob("/nvme/strata-nemochonk/models/unsloth-q8kxl/NemoChonk*.gguf")):
    ts,b=hdr(p)
    for nm,d,ty,o in ts:
        if nm=="output.weight": m=np.memmap(p,np.uint16,"r",b+o,(d[1],d[0])); print(d,ty)
X=np.fromfile("/nvme/strata-nemochonk/scratch/fin.f32",np.float32).reshape(-1,3072); X=X[np.random.default_rng(1).permutation(len(X))[:256]]; print(len(X),"states")
V=m.shape[0]; E=np.empty((len(X),V),np.float32); A=np.empty_like(E); S2=np.empty_like(E); E2=(X.reshape(-1,96,32)**2).sum(2).T   # [96][n]
B=np.empty_like(E)
t=time.time()
for r in range(0,V,8192):
    w=(m[r:r+8192].astype(np.uint32)<<16).view(np.float32); g=w.reshape(len(w),96,32); s=np.abs(g).max(2)/127; s[s==0]=1
    q=np.rint(g/s[...,None]); u=q+128; h=np.floor(u/16)*16+8-128; h2=np.floor(u/64)*64+32-128
    E[:,r:r+8192]=X@(q*s[...,None]).reshape(len(w),-1).T; A[:,r:r+8192]=X@(h*s[...,None]).reshape(len(w),-1).T; B[:,r:r+8192]=X@(h2*s[...,None]).reshape(len(w),-1).T
    S2[:,r:r+8192]=((s**2)@E2).T
print("%.0f s"%(time.time()-t)); sg=np.sqrt(S2)
for name,Y,c in (("upper 4 bits",A,np.sqrt(256/12)),("upper 2 bits",B,np.sqrt(4096/12))):
    z=(E-Y)/(sg*c); print(name,"error: rms logits %.3f, z rms %.2f, max |z| %.1f"%(np.sqrt(((E-Y)**2).mean()),np.sqrt((z**2).mean()),np.abs(z).max()))
    for k in (6,8,10,12):
        lo=(Y-k*c*sg).max(1,keepdims=True); n=((Y+k*c*sg)>=lo).sum(1); ok=[(Y[i,E[i].argmax()]+k*c*sg[i,E[i].argmax()])>=lo[i,0] for i in range(len(X))]
        print(f"  {k} sigma: candidates median {np.median(n):.0f}, p90 {np.percentile(n,90):.0f}, max {n.max()}; best found {np.mean(ok)*100:.1f} %")
