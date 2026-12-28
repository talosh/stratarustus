# tapcmp.py A B: layer dumps of the same prompt read in two ways: rows whose mixer input differs, by layer
import sys,numpy as np
def rd(f):
    b=open(f,"rb").read(); at=0; d={}
    while at<len(b):
        l,p,n=np.frombuffer(b,np.int32,3,at); x=np.frombuffer(b,np.float32,n*2048,at+12).reshape(n,2048); at+=12+n*8192
        for i in range(n): d.setdefault(int(l),{})[int(p)+i]=x[i]
    return d
a,b=rd(sys.argv[1]),rd(sys.argv[2]); shown=0
for l in sorted(a):
    rows=sorted(set(a[l])&set(b[l])); bad=[r for r in rows if a[l][r].tobytes()!=b[l][r].tobytes()]
    if bad and shown<8:
        shown+=1; r=bad[0]; print(f"layer {l}: {len(bad)} of {len(rows)} rows differ, first {bad[:6]}, last {bad[-1]}; row {r}: {int((a[l][r]!=b[l][r]).sum())} of 2048 values, by {np.abs(a[l][r]-b[l][r]).max():.2e} at a size of {np.abs(a[l][r]).max():.2f}")
if not shown: print("no layer differs:",len(a),"layers,",len(rows),"rows")
