cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; N=/nvme/strata-nemochonk/bin/strata-wm.aq16; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864
echo "### back to checkpoints $(date +%T)"; ./gpu.sh python3 ckback.py $N $Q6 $PLE WM_CK_LATE=0 WM_CK_LATE=1
L=late=$N,WM_CK_LATE=1; O=now=$N,WM_CK_LATE=0
echo "### first token $(date +%T)"; NEW=20,64,100,200,400 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 4 $O $L $L $O 2>&1
echo "### END $(date +%T)"
