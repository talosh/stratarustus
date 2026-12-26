import sys,collections,statistics as st
R=[]
for l in open(sys.argv[1]):
    if not l.startswith("call "): continue
    v=l.split(); n,parts,rows,end=int(v[1]),int(v[2]),int(v[3]),float(v[4]); th=[tuple(float(x) for x in t.split(",")) for t in v[5:-2]]; R.append((n,parts,rows,end,th,int(v[-1])))
print(len(R),"calls, mean total %.1f us, whole in %.1f %% of them"%(st.mean(r[3] for r in R),100*sum(r[5]>0 for r in R)/len(R)))
by=collections.defaultdict(list)
for r in R:
    if r[5]==0: by[min(r[1],9)].append(r)
print("experts calls | total | start max | records waited for mean/max | own share done min/mean/max | all summed max | adding up | groups taken over | lines asked for ahead a thread")
for k in sorted(by):
    v=by[k]; m=lambda f: st.median(f(r[4]) for r in v)
    print("%3d %5d | %6.1f | %4.1f | %5.1f %5.1f | %6.1f %6.1f %6.1f | %6.1f | %4.1f | %5.1f | %5.0f"%(k,len(v),st.median(r[3] for r in v),m(lambda t:max(x[0] for x in t)),m(lambda t:st.mean(x[1] for x in t)),m(lambda t:max(x[1] for x in t)),m(lambda t:min(x[2] for x in t)),m(lambda t:st.mean(x[2] for x in t)),m(lambda t:max(x[2] for x in t)),m(lambda t:max(x[3] for x in t)),m(lambda t:max(x[5] for x in t)-max(x[3] for x in t)),m(lambda t:sum(x[6] for x in t)),m(lambda t:st.mean(x[7] for x in t))))
w=[r for r in R if r[5]>0]
if w: print("with whole experts: %d calls, median %.1f, mean %.1f us"%(len(w),st.median(r[3] for r in w),st.mean(r[3] for r in w)), collections.Counter(r[5] for r in w).most_common(6))
