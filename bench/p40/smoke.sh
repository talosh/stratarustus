#!/usr/bin/env bash
# P40 smoke run (P001): single-card v0 path (`ref-forward --gpu`, experts streamed from host) with telemetry.
# usage: bench/p40/smoke.sh <run dir> <trunk.gguf> <ple-shard.gguf> [token list]
# Writes <run dir>/{gpu.csv,ram.txt,tokens.txt}; logits and logs go to <run dir>/raw/ (not in Git).
# Needs: target/p40/release/strata-wm (docs/p40/HANDOVER.md, Build), the test pin (bench/p40/pin_check.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
run=$1 trunk=$2 ple=$3
toks=${4:-9707,11,1879,525,498,30,358,2776,264,1661,3405,13,151645,198,151644,77091}
bench/p40/pin_check.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
idx=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '$2 ~ /P40/ {print $1; exit}')
# only the P40 is visible to the run, so it is device 0 there
export CUDA_VISIBLE_DEVICES=$idx
mkdir -p "$run/raw"
nvidia-smi -i "$idx" --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks_event_reasons.active \
  --format=csv -lms 500 > "$run/gpu.csv" & smi=$!
( while sleep 1; do free -m | awk '/Mem:/{print $3, $6}'; done ) > "$run/ram.txt" & ram=$!
trap 'kill $smi $ram 2>/dev/null || true' EXIT
/usr/bin/time -v target/p40/release/strata-wm ref-forward "$run/raw/out" --tokens "$toks" --gpu 0 --no-taps "$trunk" "$ple" \
  > "$run/raw/run.log" 2>&1
grep -E '^(engine|pos)|Elapsed|Maximum resident' "$run/raw/run.log" > "$run/tokens.txt"
cat "$run/tokens.txt"
