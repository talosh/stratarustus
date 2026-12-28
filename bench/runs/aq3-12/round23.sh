cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### selection, 8 rows, RTX 6000 $(date +%T)"
for w in 5 9; do echo "8-row scoring from $w rows"; WM_QSA_SC8=$w CUDA_VISIBLE_DEVICES=1 ./gpu.sh timeout 100 ./qsa_bench 2>&1 | grep -E ' [5678] rows|compar' | cut -c1-200; done
echo "### replies: old build against now with halves $(date +%T)"
NEW=20,64,100,200,400,900 WM_MAX_CTX=36864 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 1 before=$B/strata-wm.aq1 halves=$B/strata-wm.aq19,WM_PF_ONE=0,WM_SHORT_ROWS=40 before=$B/strata-wm.aq1 2>&1
echo "### END $(date +%T)"
