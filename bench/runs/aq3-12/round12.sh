cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; unset WM_MAX_CTX
cat > ids12.py <<'PY'
import json, sys
sys.path.insert(0, "/nvme/stratarustus-q8/bench/serve")
import ids_ab
D = "/nvme/stratarustus-data/models/qwen4-35b-a3b"; N = "/nvme/strata-nemochonk"; old = json.load(open(N + "/runs/qwen-ids/ids.json"))["old"]
r = ids_ab.run(sys.argv[1], D + "/trunk40-UD-Q6_K_XL.gguf", D + "/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 98304, "", N + "/runs/qwen-ids/r12.log")
print(sys.argv[2:], "ALL SAME" if r == old else {k: next((i for i, (a, b) in enumerate(zip(r[k], v)) if a != b), "len") if isinstance(v, list) else "differs" for k, v in old.items() if r.get(k) != v}, flush=True)
PY
N=/nvme/strata-nemochonk/bin/strata-wm.aq17
for v in X=1 WM_PF_ONE=0 WM_COPY=0; do env $v ./gpu.sh python3 ids12.py $N $v; done
echo "### END $(date +%T)"
