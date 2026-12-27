# NM118: replay speed of a drafter whose passes are SAVE ms cheaper: names_score.py REC.bin SAVE
import sys,io,contextlib
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); src=src[:src.index('show("no drafts"')]
rec,save=sys.argv[1],float(sys.argv[2]); g={}; sys.argv=["qsim",rec,"6.6,7.85,9.35,10.8,12.6,13.7",".45"]
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
def at(save,a,b,seeds=4):
    g["ms"][:]=[m-save*max(n,1) for n,m in enumerate([6.6,7.85,9.35,10.8,12.6,13.7])]; g["idle"]=.45-save
    return g["replay"](g["drawn"](a,b,most=4),g["T"],seeds)
for s in {0.,save}:
    r=at(s,.25,.7); print("%-14s passes %.3f ms cheaper: %.1f t/s, %.3f tokens a window"%(rec.split("/")[-1],s,r[0],r[1]),flush=True)
