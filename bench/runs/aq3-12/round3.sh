cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; N=/nvme/strata-nemochonk/bin/strata-wm.aq10; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864
for m in 512 2048; do echo "### parts of $m $(date +%T)"; ./gpu.sh timeout 110 $N part-test --tokens-file q8L.ids --at 6000,3000 --most $m $Q6 $PLE 2>&1 | grep -vE '^\[' | cut -c1-250; done
echo "### first token $(date +%T)"
W=win=$N,WM_SHORT_ROWS=100000; T=two=$N,WM_SHORT_ROWS=0,WM_PF_ONE=0; O=one=$N,WM_SHORT_ROWS=0,WM_PF_ONE=2048
NEW=16,32,48,64,96,128,200,300,500,900 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 2 $W $T $O $O $T $W 2>&1
echo "### parts, Atomic Q8 $(date +%T)"; ./gpu.sh timeout 110 $N part-test --tokens-file q8L.ids --at 6000,3000 --most 2048 $A8 $PLE 2>&1 | grep -vE '^\[' | cut -c1-250
echo "### END $(date +%T)"
