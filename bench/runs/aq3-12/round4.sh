cd /nvme/strata-nemochonk/scratch; N=/nvme/strata-nemochonk/bin/strata-wm.aq10; Q6=/nvme/stratarustus-data/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
echo "### same text beside a job, job against itself $(date +%T)"; ERR=../runs/aq4-jointcheck2.err ./gpu.sh python3 jointcheck.py $N $Q6 300
echo "### a job reads: old slices, waiting chunks $(date +%T)"; ./gpu.sh python3 readq.py $N $Q6 2 3 "WM_PF_PARTS=0" "WM_BG_LONG=1024" "WM_BG_LONG=2048" "WM_BG_LONG=4096" "WM_BG_LONG=8192"
echo "### END $(date +%T)"
