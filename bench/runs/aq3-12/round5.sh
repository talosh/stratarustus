cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; N=/nvme/strata-nemochonk/bin/strata-wm.aq10; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864
W=win=$N,WM_SHORT_ROWS=100,WM_PF_ONE=0; T=two=$N,WM_SHORT_ROWS=8,WM_PF_ONE=0; O=one=$N,WM_SHORT_ROWS=8,WM_PF_ONE=4096
echo "### first token $(date +%T)"
NEW=16,24,32,40,48,64,80,150,300,700,1500,3000 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 2 $W $T $O $O $T $W 2>&1
echo "### END $(date +%T)"
