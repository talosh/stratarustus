# the stopping rule for a drafter's recorded distributions: cutgrid.py REC.bin [MAX]: replay speed over keep/more at exponent 1
import sys,io,contextlib
src=open("/nvme/strata-nemochonk/scratch/qsim.py").read(); src=src[:src.index('show("no drafts"')]
rec=sys.argv[1]; most=int(sys.argv[2]) if len(sys.argv)>2 else 5; g={}; sys.argv=["qsim",rec,"6.6,7.85,9.35,10.8,12.6,13.7",".45"]
with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
print(rec.split("/")[-1],"at most",most); B=(.3,.4,.5,.6,.7,.8); print("keep\\more "+" ".join("%6.2f"%b for b in B))
for a in (.1,.15,.2,.25,.3,.35,.4): print("%9.2f "%a+" ".join("%6.1f"%g["replay"](g["drawn"](a,b,most=most),g["T"],2)[0] for b in B))
