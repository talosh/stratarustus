cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; N=/nvme/strata-nemochonk/bin/strata-wm.aq14; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; export WM_MAX_CTX=36864
K=keep=$N,WM_PF_SMALL=512; O=off=$N,WM_PF_SMALL=0
echo "### first token $(date +%T)"; NEW=20,40,64,100,200,400,700 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 3 $O $K $K $O 2>&1
NEW=64,300,64 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 1 "$K,WM_PF_TIME=1,WM_MEM_LOG=1" | tail -2; grep -E '^\[pf\]|prefill scratch|checkpoint at' /tmp/claude-1001/s/301294541430/scratchpad/turnq.err | tail -14 | cut -c1-230
echo "### END $(date +%T)"
