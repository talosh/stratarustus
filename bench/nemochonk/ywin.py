# medians and means of window times by rows and drafter passes: ywin.py LOG [LOG]
import sys,collections,statistics as st
def rd(f):
    d=collections.defaultdict(list); k=0
    for l in open(f):
        if l.startswith("yield text"): k=0; continue
        if l.startswith("yield "):
            p=l.split(); k+=1
            if k>8: d[(int(p[6]),int(p[2]),int(p[5]))].append(float(p[4]))
    return d
L=[rd(f) for f in sys.argv[1:]]
keys=sorted(set().union(*L)); 
for k in keys:
    if any(len(d.get(k,[]))>=20 for d in L):
        print("copied %2d rows %2d passes %d "%k+"  |  ".join("%4d x mean %6.2f median %6.2f p90 %6.2f"%(len(d[k]),st.mean(d[k]),st.median(d[k]),sorted(d[k])[len(d[k])*9//10]) if d.get(k) else "-"*40 for d in L))
