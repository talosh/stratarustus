# NM116a: the drafter with and without its routed experts: overlap by depth on the same positions, then the replay with each one's costs
import sys,numpy as np
def run(rec,idle,scale):
    src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); g={}
    ms=",".join("%.3f"%(v*scale) for v in (6.6,7.85,9.35,10.8,12.6,13.7))
    sys.argv=["qsim",rec,ms,str(idle)]
    exec(src[:src.index('show("no drafts"')],g)
    best=None
    for temp in (.7,.8,.9,1.):
        for a in (.1,.2,.3,.4):
            for b in (.2,.3,.4,.5,.6,.7):
                r=g["replay"](g["drawn"](a,b,temp=temp),g["T"],1)
                if best is None or r[0]>best[0][0]: best=(r,a,b,temp)
    r,a,b,t=best; print("   %.1f t/s, %.2f tokens, %.2f ms; drafts %s; cuts %g/%g, exponent %g"%(*r[:3]," ".join("%.2f"%v for v in r[3][:6]),a,b,t),flush=True)
    return r[0]
R="/nvme/strata-nemochonk/runs/"
print("with its experts"); b=run(R+"qrec.bin",.45,1.)
# ms holds the passes that add a row: a pass 0.2-0.25 ms cheaper makes windows of k drafts k times that cheaper; scale stands for the slots freed
for name,save,scale in (("without, nothing gained",0.,1.),("without, passes 0.2 ms cheaper",.2,1.),("without, passes 0.25 ms cheaper, slots freed (3.5 %)",.25,.965)):
    src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); g={}
    ms=[(v-save*k)*scale for k,v in enumerate((6.6,7.85,9.35,10.8,12.6,13.7))]
    sys.argv=["qsim",R+"qrec-noexp.bin",",".join("%.3f"%v for v in ms),str(.45-save)]
    import io,contextlib
    f=io.StringIO()
    with contextlib.redirect_stdout(f): exec(src[:src.index('show("no drafts"')],g)
    if name.endswith("gained"): print("without them"); print(f.getvalue().rstrip())
    best=None
    for temp in (.7,.8,1.):
        for a in (.1,.2,.3,.4):
            for bb in (.2,.3,.4,.5,.6,.7):
                r=g["replay"](g["drawn"](a,bb,temp=temp),g["T"],1)
                if best is None or r[0]>best[0][0]: best=(r,a,bb,temp)
    r,a,bb,t=best; print("%-55s %.1f t/s (%+.1f %%), %.2f tokens, %.2f ms; cuts %g/%g, exponent %g"%(name,r[0],(r[0]/b-1)*100,r[1],r[2],a,bb,t),flush=True)
