cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin/strata-wm.aq21; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### AQ12 $(date +%T)"; BASE=4000 NEW=150,300,700,1500,4000 WM_MAX_CTX=36864 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 2 whole=$B,WM_PF_GRSPLIT=0 split=$B split=$B whole=$B,WM_PF_GRSPLIT=0 2>&1
echo "### END $(date +%T)"
