#!/usr/bin/env bash
# P022 on the P40: what it costs in accuracy to read some PLE heads from the Q5 shard (16 runs; speed is not measured).
#   bench/p40/p022.sh <model dir>
# <model dir> holds the Q6 trunk, the Q6 PLE shard and Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf (or set Q5=<file>).
# Needs python3 with numpy (bench/oracle/kl.py).
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,5p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
Q5=${Q5:-$M/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf}
for f in "$trunk" "$ple" "$Q5" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
python3 -c 'import numpy' 2>/dev/null || { echo "python3 has no numpy (needed to compare logits)" >&2; exit 2; }
bench/p40/pin_check.sh || exit 1
run=bench/runs/p40-p022-ple-q5-$(date +%Y%m%d-%H%M)
mkdir -p "$run"
sum=$run/summary.txt
say() { echo "$*" | tee -a "$sum"; }
say "ple q5  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')   KL against the Q8 table, lower is better"

# logits <name> <prompt> <alt file> <heads>: leaves $out/logits.bin, or returns 1
logits() {
  local name=$1 prompt=$2 rc=0
  out=$run/raw/$name
  WM_PLE_ALT=$3 WM_PLE_ALT_HEADS=$4 WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_Q8_PLANES=1 \
    bench/p40/run.sh "$run" "$name" ref-forward '{out}' --tp --gpu '{gpu}' --no-taps --score-tail 256 \
    --tokens-file "bench/m5/prompts/$prompt.ids" --expert-vram 17.5 --expert-ram 8.6 --expert-fixed 0.93 \
    --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt "$trunk" "$ple" >/dev/null || rc=$?
  # 3 = off the pin or throttled: only timings care
  if { [ "$rc" != 0 ] && [ "$rc" != 3 ]; } || [ ! -s "$out/logits.bin" ]; then
    say "$name  FAILED rc=$rc: $(tail -3 "$run/$name.txt" 2>/dev/null | cut -c1-300)"; return 1
  fi
}

first=1
for prompt in l4-json l4-prose ctx-1900; do
  logits "$prompt-q8" "$prompt" "" "" || continue
  ref=$out
  if [ "$first" = 1 ]; then
    first=0
    logits "$prompt-control" "$prompt" "$ple" 0-15 || exit 1
    if cmp -s "$ref/logits.bin" "$out/logits.bin"; then say "control (all heads via the override, Q8 file): byte-identical, ok"
    else say "control: DIFFERENT from the normal path. The plumbing is wrong, stopping."; exit 1; fi
    rm -f "$out/logits.bin"
  fi
  for arm in "12-15 4 1.5" "8-15 8 3.0" "0-7 8 3.0" "0-15 16 6.0"; do
    read -r heads n gib <<< "$arm"
    logits "$prompt-h$heads" "$prompt" "$Q5" "$heads" || continue
    res=$(python3 bench/oracle/kl.py "$ref" "$out" | tail -1 | sed -E 's/.*KL mean ([^ ]+) p50 ([^ ]+) max ([^;]+); top-1 ([0-9.]+)%.*/KL mean \1  p50 \2  max \3  same top token \4%/')
    say "$(printf '%-9s heads %-5s (%2s in Q5, -%s GiB)  %s' "$prompt" "$heads" "$n" "$gib" "$res")"
    rm -f "$out/logits.bin"
  done
  rm -f "$ref/logits.bin"
done
grep -h '^ple: heads' "$run"/*-h0-15.txt 2>/dev/null | head -1 | sed -E 's#from .*/#from #' | tee -a "$sum"
echo
echo "----- paste from here -----"
cat "$sum"
