cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; rm -rf $T/lo; mkdir -p $T/lo
run() { n=$1; b=$2; f=$3; k=$4; shift 4; env "$@" WM_PREFILL_CHUNK=1024 WM_SCORE_DOCS=1 timeout 100 /nvme/strata-nemochonk/bin/strata-wm.$b ref-forward $T/lo/$n --tokens-file tap2304.ids --gpus 0,1 --tp --no-taps --score-tail $k $f $PLE > $T/lo/$n.log 2>&1 || echo "$n failed"; }
cmp2() { python3 - "$@" <<'PY'
import sys,numpy as np
T="/tmp/claude-1001/s/301294541430/scratchpad/lo/"; V=248320; a,b=[np.fromfile(T+n+"/logits.bin",np.uint8).reshape(-1,24+4*V)[:,24:].copy().view(np.float32) for n in sys.argv[1:3]]
s=[bool((x==y).all()) for x,y in zip(a,b)]; print(*sys.argv[1:3],"rows with the same bits",sum(s),"of",len(s),"first differing",s.index(False) if False in s else None,"largest difference %.2e"%np.abs(a-b).max(),flush=True)
PY
}
run q8half19 aq19 $A8 64 WM_PF_ONE=0; run q8one19 aq19 $A8 64 WM_PF_ONE=1536; cmp2 q8half19 q8one19
run q8half17 aq17 $A8 64 WM_PF_ONE=0; run q8one17 aq17 $A8 64 WM_PF_ONE=1536; cmp2 q8half17 q8one17; cmp2 q8half17 q8half19
run q6half17 aq17 $A6 64 WM_PF_ONE=0; run q6one17 aq17 $A6 64 WM_PF_ONE=1536; cmp2 q6half17 q6one17
echo done
