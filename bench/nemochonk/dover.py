# overlap of copies to the card, kernel reads over PCIe and computing, per card and MoE layer: dover.py FILE.sqlite
import sqlite3,sys,bisect
db=sqlite3.connect(sys.argv[1]); names=dict(db.execute("select id,value from StringIds"))
def union(iv):
    out=[]
    for s,e in sorted(iv):
        if out and s<=out[-1][1]: out[-1][1]=max(out[-1][1],e)
        else: out.append([s,e])
    return out
def length(u): return sum(e-s for s,e in u)/1e6
def both(a,b):
    out=[]; i=j=0
    while i<len(a) and j<len(b):
        s=max(a[i][0],b[j][0]); e=min(a[i][1],b[j][1])
        if s<e: out.append([s,e])
        if a[i][1]<b[j][1]: i+=1
        else: j+=1
    return out
def cut(u,a,b): return [[max(s,a),min(e,b)] for s,e in u if e>a and s<b]
for d in (0,1):
    ks=[(s,e,names[n]) for s,e,n in db.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=%d order by start"%d)]
    cp=[(s,e,b) for s,e,b in db.execute("select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=%d and copyKind=1 order by start"%d)]
    # the chunk: from the first to the last expert_k with its surroundings
    ex=[k for k in ks if k[2]=="expert_k"]; a=max(k[0] for k in ks if k[2]=="embed_k" and k[0]<ex[0][0]); b=max(k[1] for k in ks if k[2]=="write_k")
    pc=union([(s,e) for s,e,n in ks if (n=="fetch_k" or n=="unpack8_k" and e-s>150e3) and a<=s<b]); comp=union([(s,e) for s,e,n in ks if n!="fetch_k" and not (n=="unpack8_k" and e-s>150e3) and a<=s<b]); co=union([(s,e) for s,e,_ in cp if a<=s<b])
    t=(b-a)/1e6
    print("card %d: %.0f ms: computing %.0f (of these with copies running %.0f, without %.0f); copies %.0f, alone %.0f; %.2f GB; reads by kernels %.0f"%(d,t,length(comp),length(both(comp,co)),length(comp)-length(both(comp,co)),length(co),length(co)-length(both(comp,co)),sum(x[2] for x in cp if a<=x[0]<b)/1e9,length(pc)))
    # layers: groups of expert_k separated by mix_k
    mx=[k[1] for k in ks if k[2]=="mix_k" and a<=k[0]<b]; rt=[k for k in ks if k[2]=="route_k" and a<=k[0]<b]
    line=[]; prev=a
    for i,m in enumerate(mx):
        e=[k for k in ex if prev<=k[0]<m]
        # time from the last kernel before the first expert to the first expert, waits between experts
        u=union([(k[0],k[1]) for k in e]); gaps=sum(u[j+1][0]-u[j][1] for j in range(len(u)-1))/1e6
        line.append("%d:%.0f=%.0f+%.0fw c%.0f"%(i,(m-prev)/1e6,length(cut(comp,prev,m)),gaps,length(cut(co,prev,m)))); prev=m
    print("   layer: ms from the last mix_k = computing + waits between its experts, copies: "+"  ".join(line))
