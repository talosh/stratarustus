cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864
echo "### explain, job against reply $(date +%T)"
for v in "aq1 X=1" "aq15 WM_PF_PARTS=0" "aq15 WM_PF_ONE=0" "aq15 WM_PREFILL_CHUNK=512"; do set -- $v; echo "-- $v"; env $2 WM_COPY=0 WM_SHORT_ROWS=0 IDS=explain.ids ./gpu.sh python3 jointcheck.py $B/strata-wm.$1 $Q6 200 2>&1 | grep '^copy=0' | cut -c1-140; done
echo "### small scratch $(date +%T)"; N=$B/strata-wm.aq15; O=off=$N,WM_PF_SMALL=0; A=k512=$N,WM_PF_SMALL=512; K=k1024=$N,WM_PF_SMALL=1024
NEW=64,300,700,1500,100 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 3 $O $A $K $K $A $O 2>&1
NEW=64,64 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 1 "$K,WM_MEM_LOG=1" >/dev/null; grep -E 'prefill scratch: free' /tmp/claude-1001/s/301294541430/scratchpad/turnq.err | sed -n 3,6p
echo "### END $(date +%T)"
