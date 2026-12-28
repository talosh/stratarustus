cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=/nvme/strata-nemochonk/bin; N=$B/strata-wm.aq7; O=$B/strata-wm.aq1; MD=/nvme/stratarustus-data/models; Q6=$MD/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf
say() { echo "### $1 $(date +%T)"; }
say "tokens and windows"
WM_MAX_CTX=36864 ./gpu.sh timeout 100 $N window-test $A8 $PLE 2>&1 | grep -E '^T=|rows equal|rollback:|mixed' | sed -E 's/window ([0-9.]+) ms.*/\1/' | cut -c1-120 | tr '\n' ' '; echo
ge() { WM_MAX_CTX=36864 ./gpu.sh timeout 120 $2 generate --tokens-file q8L.ids --max-new 384 --gpus 0,1 --tp $3 $PLE 2>&1 >aq/$1.a7.out | grep -E '^prompt|wall' | sed -E 's/, token by token.*//' | tr '\n' ' ' | sed "s/^/$1: /"; echo; }
ge new $N $A8; ge old $O $A8; ge q6 $N $A6; cmp aq/q6.a7.out aq/q6.out && echo "Q6 tokens unchanged"
say "first token"
NEW=16,32,48,64,96,128,200,300,500,900 ./gpu.sh python3 turnq.py q8L.ids $Q6 $PLE 2 win=$N,WM_SHORT_ROWS=100000 two=$N,WM_SHORT_ROWS=0,WM_PF_ONE=0 one=$N,WM_SHORT_ROWS=0,WM_PF_ONE=2048 one=$N,WM_SHORT_ROWS=0,WM_PF_ONE=2048 two=$N,WM_SHORT_ROWS=0,WM_PF_ONE=0 win=$N,WM_SHORT_ROWS=100000 2>&1
say "copies"
WM_COPY_LOG=1 ./gpu.sh python3 copyq.py $N $Q6 ../runs/aq3-copy2.jsonl 2 500 copy=1 copy=0
say END
