"""NM155: `bench/serve/seam_schedule.py` with the speeds of 2026-12-28 (two RTX 5000s in service) and later marks for the start of a compaction. A model, not a measurement."""
import os
D=os.path.dirname(os.path.abspath(__file__))+"/../serve/"
import sys,json,re,statistics as st
src=open(D+"seam_schedule.py").read()
# today's speeds: a reply 155 t/s alone; new text 0.24 s + 0.25 ms a token (423 requests of the log)
src=src.replace("v=130*(1-s)","v=155*(1-s)").replace("rd=.15+x['new']/1200","rd=.24+x['new']/4000").replace("extra/1350","extra/3500").replace("w*1300","w*3500")
ns={"__name__":"m","__file__":"x"}; exec(src,ns)
Plan,plan,sim=ns["Plan"],ns["plan"],ns["sim"]
W=[3618,3541,5815,3611,6092,2109,2896,1991,3114,6580,6545,5150]   # the 12 updates of the log at a least share of 0.65
def show(name,p,T,runs=60):
    r=[sim(T,p,i) for i in range(runs)]; jobs=sum(x["jobs"] for x in r); h=sum(x["time"] for x in r)/3600; w=sorted(y for x in r for y in x["waits"]); d=sorted(y for x in r for y in x["dur"])
    print("%-26s %5.2f s a step | %4.1f/h, %3.0f s (p90 %3.0f), early %4.1f %% | waits >5 s %4.1f/h, >15 s %4.1f/h, all %4.0f s/h"%(name,sum(x["time"] for x in r)/runs/len(T),jobs/h,d[len(d)//2],d[len(d)*9//10],100*sum(x["early"] for x in r)/max(1,jobs),sum(y>5 for y in w)/h,sum(y>15 for y in w)/h,sum(w)/h))
for f in ("seam_schedule_trace.json","seam_schedule_trace2.json"):
    T=[dict(zip(("grow","out","gap","new"),x)) for x in json.load(open(D+f))]
    print("==",f)
    for slow in (1.,2.):   # 2: a compaction that takes twice as long (other programs)
        for start in (118784,126976,135168,143360,151552):
            rec=45000*(start-42000)/(128000-42000)
            show("%s start %d"%("busy" if slow>1 else "    ",start),plan(start=start,finish=True,count_coming=True,lo=.65,hi=.75,records=rec,pf=3400./slow,est_pf=2600.,gen=130./slow,est_gen=110.,writes=W,astray=0.,caught=2/20,slow=.8 if slow==1 else .5),T)
