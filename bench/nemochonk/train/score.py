"""what a drafter's recorded distributions are worth: overlap by depth and the replay's speed at today's costs, tuned cuts: score.py REC.bin .. (WM_FAST=1: only the overlaps)"""
import sys,os,io,contextlib
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); src=src[:src.index('show("no drafts"')]
for rec in sys.argv[1:]:
    g={}; f=io.StringIO(); old=sys.argv; sys.argv=["qsim",rec,"6.6,7.85,9.35,10.8,12.6,13.7",".45"]
    with contextlib.redirect_stdout(f): exec(src,g)
    sys.argv=old; l=[x for x in f.getvalue().split("\n") if x.startswith("depth")]
    print(rec.split("/")[-1],"overlap by depth"," ".join(x.split("cut too ")[1] for x in l),"| best token is the text's"," ".join(x.split("best ")[1].split(";")[0] for x in l),flush=True)
    if os.environ.get("WM_FAST"): continue
    best=None
    for temp in (.7,.8,.9,1.):
        for a in (.2,.3,.4):
            for b in (.3,.4,.5,.6,.7):
                r=g["replay"](g["drawn"](a,b,temp=temp),g["T"],1)
                if best is None or r[0]>best[0][0]: best=(r,a,b,temp)
    r,a,b,t=best; print("   replay %.1f t/s, %.2f tokens, %.2f ms; drafts %s; cuts %g/%g, exponent %g"%(*r[:3]," ".join("%.2f"%v for v in r[3][:6]),a,b,t),flush=True)
