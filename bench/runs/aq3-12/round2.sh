cd /nvme/strata-nemochonk/scratch; B=/nvme/strata-nemochonk/bin; N=$B/strata-wm.aq9; MD=/nvme/stratarustus-data/models; Q6=$MD/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf; PLE=$MD/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
say() { echo "### $1 $(date +%T)"; }
say "same text beside a job"
ERR=../runs/aq4-jointcheck.err ./gpu.sh python3 jointcheck.py $N $Q6 400
say "reply beside a job, shares"
FG=10000 BG=8000 ./gpu.sh python3 jointq.py $N $Q6 2 3 "WM_BG_JOINT=0 WM_BG_SHARE=0.25" "WM_BG_JOINT=0 WM_BG_SHARE=0.5" "WM_BG_JOINT=1 WM_BG_SHARE=0.5" 2>&1
say END
