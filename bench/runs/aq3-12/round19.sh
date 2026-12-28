cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; rm -rf $T/lo; mkdir -p $T/lo
run() { n=$1; f=$2; shift 2; env "$@" WM_SCORE_DOCS=1 timeout 100 /nvme/strata-nemochonk/bin/strata-wm.aq19 ref-forward $T/lo/$n --tokens-file tap400.ids --gpus 0,1 --tp --no-taps --score-tail 8 $f $PLE > $T/lo/$n.log 2>&1 || echo "$n failed"; }
run half $A8 WM_PF_ONE=0; run one $A8 WM_PF_ONE=1536; run oneb $A8 WM_PF_ONE=1536
python3 - <<'PY'
import numpy as np
T="/tmp/claude-1001/s/301294541430/scratchpad/lo/"; V=248320
d={n:np.fromfile(T+n+"/logits.bin",np.uint8).reshape(-1,24+4*V)[:,24:].copy().view(np.float32) for n in ("half","one","oneb")}
for a,b in (("half","one"),("one","oneb")): print("Q8, 400 tokens",a,"/",b,"rows with the same bits",sum(bool((x==y).all()) for x,y in zip(d[a],d[b])),"of 8, largest difference %.2e"%np.abs(d[a]-d[b]).max())
PY
echo done
