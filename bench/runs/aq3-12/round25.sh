cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; B=/nvme/strata-nemochonk/bin/strata-wm.aq21
tap() { L=$1; k=$2; shift 2; rm -f $T/tap.*; for v in "whole WM_PF_GRSPLIT=0" "split WM_PF_GRSPLIT=1"; do set -- $v "${@:3}"; env $2 $X WM_SCORE_DOCS=1 WM_TAP_ALL=1 WM_TAP_LAST=1300 WM_TAP_DUMP=$T/tap.$1 timeout 100 $B ref-forward $T/lo.$1 --tokens-file tap$L.ids --gpus 0,1 --tp --no-taps --score-tail $k $A6 $PLE > $T/tap.$1.log 2>&1 || { echo "$1 failed"; tail -3 $T/tap.$1.log; }; done; python3 tapcmp.py $T/tap.whole $T/tap.split; cmp $T/lo.whole/logits.bin $T/lo.split/logits.bin && echo "logits behind it: same bits"; }
echo "### one piece of 391 rows $(date +%T)"; X="WM_PREFILL_CHUNK=1024" tap 400 8
echo "### halves of 512 and a rest of 191 $(date +%T)"; X="WM_PREFILL_CHUNK=1024" tap 2304 64
echo "### END $(date +%T)"
