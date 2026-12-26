# a log of deepread runs: milliseconds by length of the addition: deeptab.py LOG
import re,collections,sys
o=collections.OrderedDict(); v=None
for l in open(sys.argv[1]):
    if l.startswith("== "): v=(l[3:].strip(),len(o)); o[v]=[]
    m=re.search(r"from (\d+): (\d+) tokens in (\d+) ms",l)
    if m and v: o[v].append((int(m[2]),int(m[3])))
for (n,k),r in o.items():
    d=collections.defaultdict(list)
    for a,ms in r: d[a].append(ms)
    print(f"{n:24}","  ".join(f"{a}: {'/'.join(map(str,x))}" for a,x in d.items() if a!=988))
