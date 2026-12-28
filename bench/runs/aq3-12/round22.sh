cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin; MD=/nvme/stratarustus-data/models; Q6=$MD/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864; N=$B/strata-wm.aq19
echo "### before and now $(date +%T)"; NEW=20,64,100,200,400,900 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 2 before=$B/strata-wm.aq1 now=$N now=$N before=$B/strata-wm.aq1 2>&1
echo "### checks of the final build $(date +%T)"; ./gpu.sh python3 ckback.py $N $Q6 $PLE WM_CK_LATE=0 WM_CK_LATE=1 2>&1 | cut -c1-120
./gpu.sh timeout 100 $N window-test $Q6 $PLE 2>&1 | grep -E 'rows equal|rollback:|mixed' | cut -c1-150
./gpu.sh timeout 110 $N part-test --tokens-file q8L.ids --at 6000,3000 --most 4096 $Q6 $PLE 2>&1 | grep -E 'rows behind' | cut -c1-150
(unset WM_MAX_CTX; WM_PF_ONE=0 ./gpu.sh python3 ids12.py $N WM_PF_ONE=0)
echo "### Atomic Q8 $(date +%T)"; NEW=64,200,400 ./gpu.sh python3 turnq.py q8L.ids $A8 $PLE 2 before=$B/strata-wm.aq1 now=$N 2>&1
echo "### NemoChonk $(date +%T)"; cd /nvme/stratarustus-q8; SERVE_BIN=$N /nvme/strata-nemochonk/scratch/gpu.sh python3 bench/nemochonk/serve_check.py 2>&1 | tail -4 | cut -c1-200; SERVE_BIN=$N /nvme/strata-nemochonk/scratch/gpu.sh python3 bench/nemochonk/bg_check.py 2>&1 | grep -E 'BAD|all good|SAME|fail' | cut -c1-200
echo "### END $(date +%T)"
