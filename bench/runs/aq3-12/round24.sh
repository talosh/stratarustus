cd /nvme/strata-nemochonk/scratch; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### AQ11 $(date +%T)"; ./gpu.sh python3 envab.py /nvme/strata-nemochonk/bin/strata-wm.aq20 $Q6 2 300 WM_QSA_V3_ROWS=6 WM_QSA_V3_ROWS=8
echo "### END $(date +%T)"
