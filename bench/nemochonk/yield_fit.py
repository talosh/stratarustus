import collections
R="/nvme/strata-nemochonk/runs/"
T=[list(map(int,l.split()[1].split(","))) for l in open(R+"yield.ids")]
W=[]; 
for l in open(R+"yield.log"):
    if l.startswith("yield text"): W.append([])
    elif l.startswith("yield"): a=l.split(); W[-1].append((int(a[1]),int(a[2]),int(a[3])))
B=[0,3,4,5,7,10,16,32]
g={"agent 4":range(0,4),"short 8":range(4,12),"long 2":range(12,14)}
for name,r in g.items():
    y=collections.defaultdict(list); cp=collections.defaultdict(list)
    for i in r:
        t=T[i]; idx=collections.defaultdict(list); at={a:(k) for a,rows,k in W[i]}
        for j in range(1,len(t)+1):       # text t[:j] known, last token t[j-1] = window's given
            k=tuple(t[j-3:j]) if j>=3 else None
            if j-1 in at:
                best=(0,0)
                for e in idx[k][-32:]:
                    n=3
                    while n<48 and e-n-1>=0 and t[e-n-1]==t[j-n-1]: n+=1
                    best=max(best,(n,e))
                b=max(q for q in range(len(B)) if best[0]>=B[q]); y[b].append(at[j-1])
                if best[0]:
                    e=best[1]; h=0
                    while h<15 and j+h<len(t) and e+h<j and t[e+h]==t[j+h]: h+=1
                    cp[b].append(h+1)
            if k: idx[k].append(j)
    print(name); 
    for b in sorted(y): 
        c=cp[b]; m=lambda n:sum(min(x,n) for x in c)/len(c) if c else 0
        print("  match >= %2d: %4d windows, drafter %.2f tokens; copy 4/8/16 rows %.2f %.2f %.2f"%(B[b],len(y[b]),sum(y[b])/len(y[b]),m(4),m(8),m(16)))
