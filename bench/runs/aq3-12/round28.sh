cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; rm -rf $T/lo; mkdir -p $T/lo; B=/nvme/strata-nemochonk/bin
cut -d, -f1-1200 docs22.ids > tap1200.ids
run() { n=$1; b=$2; shift 2; env "$@" WM_PF_ONE=0 WM_TC=0 timeout 100 $B/strata-wm.$b ref-forward $T/lo/$n --tokens-file tap1200.ids --gpus 0,1 --tp --no-taps --score-tail 64 $A8 $PLE > $T/lo/$n.log 2>&1 || { echo "$n failed"; tail -2 $T/lo/$n.log; }; }
run old aq1 X=1; run new aq21 X=1; run chunk aq21 WM_PREFILL_CHUNK=512
python3 - <<'PY'
import numpy as np
T="/tmp/claude-1001/s/301294541430/scratchpad/lo/"; V=248320
d={n:np.fromfile(T+n+"/logits.bin",np.uint8).reshape(-1,24+4*V)[:,24:].copy().view(np.float32) for n in ("old","new","chunk")}
for a,b in (("old","new"),("new","chunk")):
    x,y=d[a].astype(np.float64),d[b].astype(np.float64); p=np.exp(x-x.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); q=np.exp(y-y.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); kl=(p*(np.log(p+1e-30)-np.log(q+1e-30))).sum(1)
    print(f"{a} / {b}: same bits {int((d[a]==d[b]).all(1).sum())} of {len(x)} rows, first row by {np.abs(x[0]-y[0]).max():.2e}, any row {np.abs(x-y).max():.2e}, KL mean {kl.mean():.2e}, same best token {int((x.argmax(1)==y.argmax(1)).sum())}")
PY
echo done
