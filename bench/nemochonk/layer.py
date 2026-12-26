# timeline of a MoE layer on one card: layer.py FILE.sqlite CARD LAYER [LAYERS]
import sqlite3,sys
db=sqlite3.connect(sys.argv[1]); d=int(sys.argv[2]); L=int(sys.argv[3]); names=dict(db.execute("select id,value from StringIds"))
ks=[(s,e,names[n],st) for s,e,n,st in db.execute("select start,end,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=%d order by start"%d)]
cp=[(s,e,b,k,st) for s,e,b,k,st in db.execute("select start,end,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=%d order by start"%d)]
ex=[k for k in ks if k[2]=="expert_k"]
mx=[k[1] for k in ks if k[2]=="mix_k"]
a=mx[L-1]; b=mx[L]
print("layer %d: %.1f ms"%(L,(b-a)/1e6))
# merged runs of kernels by name
ev=[]
for s,e,n,st in ks:
    if e>a and s<b: ev.append((s,e,"K",n,0))
for s,e,by,k,st in cp:
    if e>a and s<b: ev.append((s,e,"IN" if k==1 else "OUT" if k==2 else "C%d"%k,"copy",by))
ev.sort()
out=[]
for s,e,t,n,by in ev:
    if out and out[-1][2]==t and out[-1][3]==n and (s-out[-1][1])<30e3: out[-1][1]=max(out[-1][1],e); out[-1][4]+=1; out[-1][5]+=by
    else: out.append([s,e,t,n,1,by])
last={"K":a,"IN":a,"OUT":a}
for s,e,t,n,c,by in out:
    g=(s-last.get(t,a))/1e6; last[t]=max(last.get(t,a),e)
    if t=="K" and (e-s)<0.15e6 and g<0.05: continue
    print("%7.2f %7.2f  %-4s %-12s x%-4d %s%s"%((s-a)/1e6,(e-s)/1e6,t,n,c,"%.1f MB  "%(by/1e6) if by else "","  <- %.2f ms nothing of this kind"%g if g>0.1 else ""))
