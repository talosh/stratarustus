# kldocs.sh OUTDIR DOCS TAIL name:model:ENV=.. ...  each variant one load
cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; O=$1; ND=$2; K=$3; shift 3; mkdir -p $O
for s in "$@"; do IFS=: read -r n m e <<< "$s"; f=$A8; [ $m = 6 ] && f=$A6; mkdir -p $O/$n; env WM_SCORE_DOCS=$ND ${e//;/ } timeout 900 ${BIN:-$NEW} ref-forward $O/$n --tokens-file docs$ND.ids --gpus 0,1 --tp --no-taps --score-tail $K $f $PLE > $O/$n.log 2>&1; echo "$n rc $? $(tail -1 $O/$n.log | cut -c1-120)"; done
