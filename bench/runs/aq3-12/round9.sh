cd /nvme/strata-nemochonk/scratch; N=/nvme/strata-nemochonk/bin/strata-wm.aq15; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### copies $(date +%T)"; WM_COPY_LOG=1 ./gpu.sh python3 copyq.py $N $Q6 ../runs/aq3-copy3.jsonl 2 500 copy=1 copy=0
echo "### END $(date +%T)"
