cd /nvme/strata-nemochonk/scratch; export BIN=/nvme/strata-nemochonk/bin/strata-wm.aq17
echo "### rows in a piece or the path $(date +%T)"
./gpu.sh bash /nvme/stratarustus-q8/bench/aq/kldocs.sh kd 22 64 "one512:8:WM_PF_ONE=1536;WM_PREFILL_CHUNK=512" "half2k:8:WM_PF_ONE=0;WM_PREFILL_CHUNK=2048"
python3 - <<'PY'
import numpy as np
V=248320; L={n:np.memmap(f"kd/{n}/logits.bin",np.uint8,"r").reshape(-1,24+4*V) for n in ("half","one","one512","half2k")}
def d(a,b):
    m=0; same=0; n=len(L[a])
    for i in range(0,n,4):
        x=np.frombuffer(L[a][i,24:].tobytes(),np.float32); y=np.frombuffer(L[b][i,24:].tobytes(),np.float32); same+=(x.tobytes()==y.tobytes()); m=max(m,float(np.abs(x-y).max()))
    print(f"{a} / {b}: {same} of {len(range(0,n,4))} positions with the same bits, largest difference {m:.3f}")
d("half","one512"); d("one","half2k"); d("half","one"); d("half","half2k")
PY
echo "### END $(date +%T)"
