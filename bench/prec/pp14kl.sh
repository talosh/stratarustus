#!/bin/bash
# PP-14 analysis: KL of every teacher-forced src-2k arm (tail >= 1791) against R6 (GPU exact Q6 = arm none), RW (CPU
# UD-Q8_K_XL) and RB (CPU BF16, when present), and paired block-bootstrap of each donor arm vs none against RW / RB.
set -u
cd "$(dirname "$0")/../.."
P=/mnt/StorageMedia/agent/pp-weights; T=$P/kltree/src-2k; R=bench/runs/pp14; PY=upstream/.venv/bin/python
mkdir -p $T
ln -sfn $P/rw-q8-cpu/src-2k $T/RW; [ -s $P/rb-bf16-cpu/src-2k/logits.bin ] && ln -sfn $P/rb-bf16-cpu/src-2k $T/RB
for d in $P/tf/*/; do a=$(basename $d); [ -s $d/logits.bin ] && ln -sfn ${d%/} $T/$a; done
for a in x2f x2 int8; do ln -sfn /mnt/StorageMedia/agent/pp-route/tf/$a $T/gpu-$a; done
refs="none RW"; [ -e $T/RB ] && refs="$refs RB"
{
  for ref in $refs; do
    echo "## KL vs $ref (src-2k, teacher-forced tail 257)"
    for a in $(ls $T); do [ $a = $ref ] && continue; printf "%-14s %s\n" $a "$($PY bench/oracle/kl.py $T/$ref $T/$a --from 1791 2>&1 | tail -1 | sed 's/.*: n=/n=/')"; done
  done
  for ref in RW RB; do [ -e $T/$ref ] || continue
    echo "## paired vs none, reference $ref (block bootstrap, 95% interval of the relative change of mean KL)"
    for a in $(ls $T | grep -E "^(q8|bf)-"); do printf "%-14s %s\n" $a "$($PY bench/qual/kl_paired.py $P/kltree $ref none $a src-2k 2>&1 | tail -1)"; done
  done
} > $R/kl-summary.txt 2>&1
cat $R/kl-summary.txt
