# a profiled addition, per card and piece: how long something computes, how long only a PCIe read (fetch_k, unpack8_k from RAM) keeps the card busy, how long nothing runs; what ran before and after the gaps
import sqlite3,sys,collections
db=sqlite3.connect(sys.argv[1]); piece=int(sys.argv[2]) if len(sys.argv)>2 else -1
names=dict(db.execute("select id,value from StringIds"))
ks=[(s,e,d,st,names[n]) for s,e,d,st,n in db.execute("select start,end,deviceId,streamId,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
cp=[(s,e,d,k,b) for s,e,d,k,b in db.execute("select start,end,deviceId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY order by start")]
def union(iv):
    out=[]
    for s,e in sorted(iv):
        if out and s<=out[-1][1]: out[-1][1]=max(out[-1][1],e)
        else: out.append([s,e])
    return out
def length(u): return sum(e-s for s,e in u)
def minus(a,b):   # parts of a not covered by b
    out=[]; j=0
    for s,e in a:
        while j<len(b) and b[j][1]<=s: j+=1
        i=j; at=s
        while i<len(b) and b[i][0]<e:
            if b[i][0]>at: out.append([at,b[i][0]])
            at=max(at,b[i][1]); i+=1
        if at<e: out.append([at,e])
    return out
devs=sorted({k[2] for k in ks})
for d in devs:
    mine=[k for k in ks if k[2]==d]
    cuts=[k[0] for k in mine if k[4]=="embed_k"]
    # pieces start at an embedding of the streams; two of those within 50 ms belong together
    st=[c for i,c in enumerate(cuts) if i==0 or c-cuts[i-1]>50e6]
    a=st[piece]; b=st[piece+1] if piece+1<len(st) and piece!=-1 else mine[-1][1]
    w=[k for k in mine if k[0]>=a and k[1]<=b]
    pc=[k for k in w if k[4]=="fetch_k" or (k[4]=="unpack8_k" and k[1]-k[0]>150e3)]
    ids={id(k) for k in pc}
    comp=union([(k[0],k[1]) for k in w if id(k) not in ids]); only=minus(union([(k[0],k[1]) for k in pc]),comp); allk=union([(k[0],k[1]) for k in w]); idle=minus([[a,b]],allk)
    fo=minus(union([(k[0],k[1]) for k in pc if k[4]=="fetch_k"]),comp); uo=minus(union([(k[0],k[1]) for k in pc if k[4]=="unpack8_k"]),comp)
    print("card %d: %.0f ms; computing %.0f, only fetching %.0f, only unpacking from RAM %.0f, idle %.0f (%d gaps over 50 us: %.0f ms)"%(d,(b-a)/1e6,length(comp)/1e6,length(fo)/1e6,length(uo)/1e6,length(idle)/1e6,sum(e-s>50e3 for s,e in idle),sum(e-s for s,e in idle if e-s>50e3)/1e6))
    c=[x for x in cp if x[2]==d and x[0]>=a and x[1]<=b]
    for kind,n in ((1,"to the card"),(2,"to RAM")):
        u=union([(x[0],x[1]) for x in c if x[3]==kind]); by=sum(x[4] for x in c if x[3]==kind)
        if u: print("   copies %s: %.2f GB in %.0f ms (%.1f GB/s)"%(n,by/1e9,length(u)/1e6,by/length(u)))
    # what a gap waits for: the kernel after it
    after=collections.Counter(); num=collections.Counter(); starts=sorted((k[0],k[4]) for k in w); import bisect
    for s,e in minus([[a,b]],comp):
        if e-s<20e3: continue
        i=bisect.bisect_left(starts,(e-1,"")); nm=starts[i][1] if i<len(starts) else "end"; after[nm]+=e-s; num[nm]+=1
    print("   not computing before: "+", ".join("%s %.0f ms (%d)"%(n,v/1e6,num[n]) for n,v in after.most_common(8)))
    tot=collections.Counter(); cnt=collections.Counter()
    for k in w: tot[k[4]]+=k[1]-k[0]; cnt[k[4]]+=1
    print("   "+", ".join("%s %.0f (%d)"%(n,v/1e6,cnt[n]) for n,v in tot.most_common(26)))
