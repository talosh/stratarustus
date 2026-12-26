# products of a prompt by grid: number, median with and without a fetch_k running beside them
import sqlite3,sys,bisect,statistics as st
d=sqlite3.connect(sys.argv[1]); nm={i:v for i,v in d.execute("select id,value from StringIds")}
for dev in (0,1):
    k=[r for r in d.execute("select start,end,shortName,gridX,gridY,gridZ,streamId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,))]
    f=[(a,b) for a,b,n,*_ in k if nm[n]=="fetch_k"]; fs=[a for a,b in f]; fe=sorted(b for a,b in f)
    g={}
    for a,b,n,x,y,z,s in k:
        if nm[n]!=(sys.argv[2] if len(sys.argv)>2 else "mm_k"): continue
        on=sum(max(0,min(b,q)-max(a,p)) for p,q in f[max(0,bisect.bisect_left(fs,a)-4):bisect.bisect_right(fs,b)])/(b-a)
        g.setdefault((x,y,z),[[],[]])[on>.5].append((b-a)/1e3)
    print("card",dev,"sum %.0f ms"%(sum(sum(v[0])+sum(v[1]) for v in g.values())/1e3))
    for s,v in sorted(g.items(),key=lambda t:-(sum(t[1][0])+sum(t[1][1])))[:9]:
        print("  grid",s,"alone %d x %.0f us, beside a fetch %d x %.0f us, %.0f ms"%(len(v[0]),st.median(v[0] or [0]),len(v[1]),st.median(v[1] or [0]),(sum(v[0])+sum(v[1]))/1e3))
