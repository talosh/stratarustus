# winlog.py ENGINE_LOG: windows of a reply beside a reading job, by how many windows ago a slice ran (logwin.patch, WM_LOG_WIN=1 WM_BG_TRACE=1, read_speed.py with ERR=FILE)
import re,sys,statistics as st
seq=[]
for l in open(sys.argv[1]):
    if l.startswith("[w]"):
        v=[float(x) for x in re.findall(r"[\d.]+",l)]; seq.append(("w",v))
    elif (m:=re.match(r"\[bg\] slice at (\d+) idle=(\w+) ([\d.]+) ms",l)): seq.append(("s",[int(m[1]),m[2]=="true",float(m[3])]))
g={}
since=None; busy=False; n=0
for i,(k,v) in enumerate(seq):
    if k=="s":
        since=0; busy=not v[1]; n+=1; continue
    # a window: how many windows since a slice; beside a job when a slice lies among the 12 around it
    near=any(a=="s" and not b[1] for a,b in seq[max(0,i-12):i+12])
    key="alone" if not near else "%d behind a slice"%min(since,8) if since is not None else "?"
    if v[7]<=6: g.setdefault(key,[]).append(v)
    if since is not None: since+=1
S=[v[2] for k,v in seq if k=="s" and not v[1]]
print("slices beside a reply: %d, median %.1f ms, 90 %% %.1f, sum %.2f s"%(len(S),st.median(S),sorted(S)[len(S)*9//10],sum(S)/1e3))
print("%-20s %5s %7s %7s %8s %8s %5s %5s | rows, uses, whole, half"%("windows","n","total","launch","routings","experts","end","tier"))
for k in sorted(g,key=lambda k:(k!="alone",k)):
    v=g[k]; f=lambda i:st.median(x[i] for x in v); print("%-20s %5d %7.1f %7.2f %8.1f %8.1f %5.1f %5.2f | %.1f %.0f %.0f %.0f"%(k,len(v),*[f(i) for i in range(6)],f(7),f(8),f(9),f(10)))
