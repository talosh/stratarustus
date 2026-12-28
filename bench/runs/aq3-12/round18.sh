cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; rm -rf $T/tap.* $T/lo; mkdir -p $T/lo
run() { n=$1; shift; env "$@" WM_SCORE_DOCS=1 timeout 100 /nvme/strata-nemochonk/bin/strata-wm.aq19 ref-forward $T/lo/$n --tokens-file ${F} --gpus 0,1 --tp --no-taps --score-tail 8 $A6 $PLE > $T/lo/$n.log 2>&1 || echo "$n failed"; }
for L in 400 2304; do F=tap$L.ids
run half$L WM_PF_ONE=0 WM_PREFILL_CHUNK=1024; run one$L WM_PF_ONE=1536 WM_PREFILL_CHUNK=1024; run oneb$L WM_PF_ONE=1536 WM_PREFILL_CHUNK=1024; run nomtp$L WM_PF_ONE=1536 WM_PREFILL_CHUNK=1024 WM_CUDA_SYNC=1
python3 - $L <<'PY'
import sys,numpy as np
T="/tmp/claude-1001/s/301294541430/scratchpad/lo/"; V=248320; L=sys.argv[1]
d={n:np.fromfile(T+n+L+"/logits.bin",np.uint8).reshape(-1,24+4*V)[:,24:].copy().view(np.float32) for n in ("half","one","oneb","nomtp")}
for a,b in (("half","one"),("one","oneb"),("one","nomtp")): print(L,"tokens",a,"/",b,"rows with the same bits",[bool((x==y).all()) for x,y in zip(d[a],d[b])],"largest difference %.2e"%np.abs(d[a]-d[b]).max())
PY
done; echo done
