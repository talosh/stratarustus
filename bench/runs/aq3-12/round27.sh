cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin; N=$B/strata-wm.aq21; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### the drafter behind a split prompt $(date +%T)"; ./gpu.sh python3 draftsame.py $N $Q6 WM_PF_GRSPLIT=0 WM_PF_GRSPLIT=1
echo "### checks $(date +%T)"; export WM_MAX_CTX=36864
./gpu.sh timeout 110 $N part-test --tokens-file q8L.ids --at 6000,3000 --most 4096 $Q6 $PLE 2>&1 | grep -E 'rows behind' | cut -c1-150
./gpu.sh timeout 100 $N window-test $Q6 $PLE 2>&1 | grep -E 'rows equal|rollback:|mixed' | cut -c1-150
(unset WM_MAX_CTX; WM_PF_ONE=0 ./gpu.sh python3 ids12.py $N WM_PF_ONE=0)
echo "### Atomic Q8, old and new without tensor cores $(date +%T)"; NEW=64,200,400 ./gpu.sh python3 turnq.py q8L.ids $A8 $PLE 1 before=$B/strata-wm.aq1,WM_TC=0 now=$N,WM_TC=0,WM_PF_ONE=0,WM_SHORT_ROWS=40 2>&1 | grep replies
echo "### END $(date +%T)"
