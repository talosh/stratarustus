# abba.sh log -> per run: t/s, ms a window, ms without the CPU's experts, tokens a window
import re,sys
run=None; R=[]
for l in open(sys.argv[1]):
    if l.startswith("=="): run=[l[3:].strip(),[],None]; R.append(run)
    m=re.search(r"(\d+) windows of ([\d.]+) ms with ([\d.]+)",l)
    if m and run: run[1].append((int(m[1]),float(m[2]),float(m[3]),float(re.search(r"experts ([\d.]+)",l)[1]),float(re.search(r"routings ([\d.]+)",l)[1])))
    m=re.search(r"tier None: replies ([\d.]+)",l)
    if m and run: run[2]=float(m[1])
for n,w,t in R:
    k=sum(x[0] for x in w)
    if not k: print(n,"no windows"); continue
    a=lambda i:sum(x[0]*x[i] for x in w)/k
    print(f"{n[-44:]:44s} {t} t/s, window {a(1):.2f} ms, without experts {a(1)-a(3):.2f}, routings {a(4):.2f}, {a(2):.2f} tokens")
