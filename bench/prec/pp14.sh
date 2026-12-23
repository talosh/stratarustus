#!/bin/bash
# PP-14: first real weight-mixture trial (Q8_0 donor rows for routed expert down projections; WM_DOWN_DONOR).
# Teacher-forced src-2k (2048 tokens, eager single-token decode: the donor kernel's path), exact arithmetic so the
# weight change is isolated (f32 activations, f32 KV and QSA keys). Arms: none, the best whole layer (256 experts),
# the top 256 experts by calibrated score (equal payload), 256 random (control), then 80 / 160 / 320 top and random,
# and 1280 top / random (dose-response, out of budget). KL of each against R6 (none), RW (CPU UD-Q8_K_XL) and RB (CPU
# BF16) over positions >= 1791 (bench/prec/pp14kl.sh once the CPU references finish).
set -u
cd "$(dirname "$0")/../.."
source /mnt/StorageMedia/agent/stratarustus-bench.env
B=${BIN:-target/prec10/release/strata-wm}; P=/mnt/StorageMedia/agent/pp-weights
Q8=/mnt/ssd_cache/Strata-data-0229/models/qwen4-35b-a3b/trunk40-UD-Q8_K_XL.gguf
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
R=bench/runs/pp14; S=$P/sets; mkdir -p $R $S $P/tf
upstream/.venv/bin/python bench/prec/pp14rank.py $P/down-delta.bin $S $P/calib/*.calib > /dev/null
cp $S/summary.txt $R/rank-summary.txt; head -400 $S/rank.tsv > $R/rank-top400.tsv
for f in $S/*.set; do echo "$(basename $f): $(sha256sum < $f | cut -c1-16) $(wc -l < $f) lines"; done > $R/sets.txt
{ echo "binary: $(sha256sum $B)"; echo "donor: $Q8 (prepared $(sha256sum < $Q8.prepared.json | cut -c1-16))"; echo "fixture: $(sha256sum /mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens)"; } > $R/config.txt
f=/mnt/StorageMedia/agent/stratarustus-ctx/src-2k.tokens; n=$(awk -F, '{print NF}' $f)
run() { a=$1; shift; [ -s $P/tf/$a/logits.bin ] && return; mkdir -p $P/tf/$a
  env WM_Q8_PLANES=1 WM_MAX_CTX=$((n + 512)) WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32 "$@" flock $GPU_LOCK $B ref-forward $P/tf/$a --gpus 0,1 --tp --no-taps --tokens-file $f --logits-from $((n - 257)) $W > $P/tf/$a.log 2>&1 || { echo "FAIL $a"; tail -3 $P/tf/$a.log; }
  echo "$a: $* | $(grep -c 'weight mixture: layer' $P/tf/$a.log) layers with donor rows, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')" >> $R/arms.txt; }
run none
L=$(ls $S/layer*.set | head -1)
for s in $(basename $L .set) top256 rand256 top80 rand80 top160 rand160 top320 rand320 top1280 rand1280; do
  run q8-$s WM_DOWN_DONOR=$Q8 WM_DOWN_DONOR_SET=$S/$s.set
done
echo done > $R/DONE
