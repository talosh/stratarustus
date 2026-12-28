cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; T=/tmp/claude-1001/s/301294541430/scratchpad; rm -rf $T/tap.* $T/lo
for v in "half WM_PF_ONE=0" "one WM_PF_ONE=1536"; do set -- $v; env $2 WM_PREFILL_CHUNK=1024 WM_SCORE_DOCS=1 WM_TAP_ALL=1 WM_TAP_LAST=200 WM_TAP_DUMP=$T/tap.$1 timeout 200 /nvme/strata-nemochonk/bin/strata-wm.aq19 ref-forward $T/tapout --tokens-file tap2304.ids --gpus 0,1 --tp --no-taps --score-tail 64 $A8 $PLE > $T/tap.$1.log 2>&1; echo "$1 rc $? $(stat -c %s $T/tap.$1)"; done
python3 tapcmp.py $T/tap.half $T/tap.one; echo done
