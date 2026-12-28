cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; R=/nvme/strata-nemochonk; N=$R/bin/strata-wm.aq13; MD=/nvme/stratarustus-data/models; Q6=$MD/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; X=/nvme/stratarustus-q8/bench
export WM_MAX_CTX=36864; F='^\[|captured'
echo "### jobs read as replies do $(date +%T)"; WM_SHORT_ROWS=0 WM_COPY=0 ./gpu.sh python3 jointcheck.py $N $Q6 200 | cut -c1-200
echo "### windows $(date +%T)"; for M in $Q6 $A8; do ./gpu.sh timeout 100 $N window-test $M $PLE 2>&1 | grep -E 'rows equal|rollback:|mixed' | cut -c1-150; done
echo "### shared windows $(date +%T)"; ./gpu.sh timeout 100 $N joint-test --tokens-file q8L.ids --at 6000,9000 $Q6 $PLE 2>&1 | grep -vE "$F" | cut -c1-160 | head -4
echo "### parts $(date +%T)"; for m in 1024 4096; do ./gpu.sh timeout 110 $N part-test --tokens-file q8L.ids --at 6000,3000 --most $m $Q6 $PLE 2>&1 | grep -vE "$F" | cut -c1-220; done
echo "### copies $(date +%T)"; grep -m1 copyq round1.sh | sed 's/^/# /' | cut -c1-300
echo "### recorded tokens $(date +%T)"; ./gpu.sh python3 - <<'PY'
import json, sys
sys.path.insert(0, "/nvme/stratarustus-q8/bench/serve")
import ids_ab
D = "/nvme/stratarustus-data/models/qwen4-35b-a3b"; N = "/nvme/strata-nemochonk"; old = json.load(open(N + "/runs/qwen-ids/ids.json"))["old"]
r = ids_ab.run(N + "/bin/strata-wm.aq13", D + "/trunk40-UD-Q6_K_XL.gguf", D + "/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 98304, "", N + "/runs/qwen-ids/aq13.log")
print({k: r.get(k) == v for k, v in old.items()}, "ALL SAME" if r == old else "DIFFERENT")
PY
echo "### server's background test $(date +%T)"; ./gpu.sh python3 $X/serve/bg_test.py $N $Q6 $PLE $R/runs/aq13-bg.json --ctx 65536 2>&1 | tail -25 | cut -c1-260
echo "### END $(date +%T)"
