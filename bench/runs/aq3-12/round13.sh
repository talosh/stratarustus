cd /nvme/strata-nemochonk/scratch; export BIN=/nvme/strata-nemochonk/bin/strata-wm.aq17
echo "### one piece against halves $(date +%T)"
./gpu.sh bash /nvme/stratarustus-q8/bench/aq/kldocs.sh kd 22 64 "half:8:WM_PF_ONE=0;WM_PREFILL_CHUNK=1024" "one:8:WM_PF_ONE=1536;WM_PREFILL_CHUNK=1024" "half2:8:WM_PF_ONE=0;WM_PREFILL_CHUNK=512"
nice python3 /nvme/stratarustus-q8/bench/aq/kldocs.py kd 22 64 exact half one half2 tc
echo "### END $(date +%T)"
