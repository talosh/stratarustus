# how often a copied token is right, by length of the match: over recorded replies (prompt given), longest of the 32 latest matches, latest on a tie
import collections,sys
R="/nvme/strata-nemochonk/runs/"
def ids(f): return [list(map(int,l.split()[1].split(","))) for l in open(R+f) if len(l.split())>1]
A=ids("agent.ids"); S=ids("prompts.ids")
sets=[]
def replies(f,P,per):
    L=[list(map(int,l.split()[1].split(","))) for l in open(R+f) if l.startswith("ids")]
    for i,l in enumerate(L): sets.append((P[i%per],l,f))
replies("nm50-wide.log",A[:2],2); replies("nm49-long.log",A[:2],2); replies("nm49-copy.log",A,4); replies("nm42.log",S,4)
B=[3,4,5,7,10,16,32]
def bucket(n): return max(i for i,b in enumerate(B) if n>=b)
def run(group):
    first=collections.Counter(); fn=collections.Counter(); lat=collections.Counter(); ln=collections.Counter()
    for p,l,f in group:
        t=p+l; idx=collections.defaultdict(list)
        for i in range(3,len(t)):
            k=tuple(t[i-3:i])
            if i>=len(p):
                c=idx[k][-32:]; best=(0,0)
                for e in c:
                    n=3
                    while n<48 and e-n-1>=0 and t[e-n-1]==t[i-n-1]: n+=1
                    best=max(best,(n,e))
                if best[0]:
                    b=bucket(best[0]); e=best[1]; h=0
                    while h<15 and i+h<len(t) and e+h<i and t[e+h]==t[i+h]: h+=1
                    fn[b]+=1; first[b]+=h>0; lat[b]+=max(0,h-1); ln[b]+=max(0,h-1)+(0<h<15)
            idx[k].append(i)
    return [(B[b],fn[b],round(first[b]/max(1,fn[b]),3),round(lat[b]/max(1,ln[b]),3)) for b in sorted(fn)]
print("match length, times, first right, later right")
print("code edits:",run([s for s in sets if s[2] in("nm50-wide.log","nm49-long.log")]))
print("4 agent   :",run([s for s in sets if s[2]=="nm49-copy.log"]))
print("short talk:",run([s for s in sets if s[2]=="nm42.log"]), len([s for s in sets if s[2]=="nm42.log"]))
