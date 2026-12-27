import re,sys,statistics as st,collections
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    m=re.match(r"(\S+) .*?([\d.]+) ms a window, (\d+) windows of ([\d.]+) tokens, ([\d.]+) t/s",l)
    if m: d.setdefault(m[1],[]).append((float(m[2]),float(m[5])))
for k,v in d.items(): print(f"{k:8} {len(v)} runs: {st.median(x[0] for x in v):.2f} ms a window (mean {st.mean(x[0] for x in v):.2f}, {min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}), {st.median(x[1] for x in v):.1f} t/s (mean {st.mean(x[1] for x in v):.1f})")
if len(d)==2:
    a,b=d.values(); r=[y[0]/x[0]-1 for x,y in zip(a,b)]; print("new against old, pair by pair:"," ".join(f"{x*100:+.1f}%" for x in r),f"mean {st.mean(r)*100:+.1f} % +- {st.stdev(r)/len(r)**.5*100:.1f}")
