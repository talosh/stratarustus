# swp.py LOG: a sweep of two_c.sh in one process: ms a window by setting, against the first setting round by round (the first round is left out)
import re,sys,collections
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    m=re.search(r"round (\d+).*\[(.*?)\]: ([\d.]+) ms a window.*?([\d.]+) t/s",l)
    if m: d.setdefault(m[2],[]).append((int(m[1]),float(m[3]),float(m[4])))
first=next(iter(d)); b={r:x for r,x,_ in d[first]}
for k,v in d.items():
    v=[x for x in v if x[0]>0 and x[0] in b]; r=[100*(x[1]/b[x[0]]-1) for x in v]; m=sum(r)/len(r); e=(sum((x-m)**2 for x in r)/max(1,len(r)-1)/len(r))**.5
    print("%-70s %.2f ms %6.1f t/s  %+.1f %% +- %.1f"%(k,sum(x[1] for x in v)/len(v),sum(x[2] for x in v)/len(v),m,e))
