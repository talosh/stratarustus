# NM61: costs of copied windows by rows, and what the drafter's windows bring where a match exists, by its length
import collections,statistics as st
R="/nvme/strata-nemochonk/runs/"
T=[list(map(int,l.split()[1].split(","))) for l in open(R+"yield.ids")]
def load(f):
    W=[]
    for l in open(R+f):
        if l.startswith("yield text"): W.append([])
        elif l.startswith("yield"):
            a=l.split(); W[-1].append((int(a[1]),int(a[2]),int(a[3]),float(a[4]),int(a[5]),int(a[6])))
    return W
C,N=load("yield64.log"),load("yield64n.log")
print("copied windows, ms by rows (first 20 windows of a text left out):")
by=collections.defaultdict(list)
for w in C:
    for a in w[20:]:
        if a[5]: by[a[1]].append((a[3],a[2]))
for r in sorted(by): v=[x[0] for x in by[r]]; print("  %2d rows: n %4d median %.1f mean %.1f kept+1 %.2f"%(r,len(v),st.median(v),st.mean(v),st.mean(x[1] for x in by[r])))
xs=[(r,x[0]) for r in by for x in by[r]]
n=len(xs); mx=sum(a for a,_ in xs)/n; my=sum(b for _,b in xs)/n; s=sum((a-mx)*(b-my) for a,b in xs)/sum((a-mx)**2 for a,_ in xs)
print("  fit: %.2f + %.2f a row"%(my-s*mx,s))
d=[a for w in N for a in w[20:]]
print("drafted windows: %.2f ms mean, %.2f median, %.2f tokens"%(st.mean(a[3] for a in d),st.median(a[3] for a in d),st.mean(a[2] for a in d)))
B=[0,3,4,5,7,10,16,32]
def best(t,idx,j):
    k=tuple(t[j-3:j]) if j>=3 else None; b=(0,0)
    for e in idx[k][-32:]:
        n=3
        while n<48 and e-n-1>=0 and t[e-n-1]==t[j-n-1]: n+=1
        b=max(b,(n,e))
    return b
tot=collections.defaultdict(list); cost=collections.defaultdict(list); grp=collections.defaultdict(lambda:collections.defaultdict(list)); cp=collections.defaultdict(list)
for i,(t,w) in enumerate(zip(T,N)):
    at={a[0]:a for a in w}; idx=collections.defaultdict(list); g="agent" if i<4 else "short" if i<12 else "edit"
    for j in range(1,len(t)+1):
        if j-1 in at:
            b=best(t,idx,j); q=max(q for q in range(len(B)) if b[0]>=B[q]); a=at[j-1]
            tot[q].append(a[2]); cost[q].append(a[3]); grp[g][q].append((a[2],a[3]))
            if b[0]:
                e=b[1]; h=0
                while h<15 and j+h<len(t) and e+h<j and t[e+h]==t[j+h]: h+=1
                cp[q].append(h+1)
        if j>=3: idx[tuple(t[j-3:j])].append(j)
for q in sorted(tot):
    m=lambda n: sum(min(x,n) for x in cp[q])/len(cp[q]) if cp[q] else 0
    print("match >= %2d: %4d windows, %.2f tokens, median %.1f ms (%.0f t/s); copied 4/8/16 rows bring %.2f %.2f %.2f | "%(B[q],len(tot[q]),st.mean(tot[q]),st.median(cost[q]),1e3*st.mean(tot[q])/st.median(cost[q]),m(4),m(8),m(16))+"  ".join("%s %.2f (%d)"%(g,st.mean(x[0] for x in grp[g][q]),len(grp[g][q])) for g in grp if grp[g][q]))
