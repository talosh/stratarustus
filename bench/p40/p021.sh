#!/usr/bin/env bash
# P021 on the P40: does the whole PLE table stay in RAM beside the engine? (5 runs; the resident ones come last, because
# the table stays cached for whatever runs next.)
#   bench/p40/p021.sh <model dir>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,4p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
VRAM=${VRAM:-19} RAM=${RAM:-7.3}
run=bench/runs/p40-p021-resident-$(date +%Y%m%d-%H%M)
mkdir -p "$run"
sum=$run/summary.txt
say() { echo "$*" | tee -a "$sum"; }
say "resident  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')  vram $VRAM  ram $RAM  fixed 0.93"
i=0
for res in 0 0 1 1 1; do
  i=$((i + 1)) rc=0 name=run$i
  WM_PLE_RESIDENT=$res WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
    bench/p40/run.sh "$run" "$name" generate --tp --gpus '{gpu}' --tokens-file bench/m5/prompts/ctx-1900.ids --max-new 128 \
    --expert-vram "$VRAM" --expert-ram "$RAM" --expert-fixed 0.93 --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt \
    "$trunk" "$ple" >/dev/null || rc=$?
  txt=$run/$name.txt
  line=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/^prompt ([0-9]+) tokens in ([0-9.]+) s \(([0-9.]+) t\/s.*median ([0-9.]+) ms.*/prompt \2 s  \3 t\/s  decode \4 ms/')
  faults=$(grep -oE '^major faults: .*' "$txt" | sed -E 's/major faults: ([0-9]+) in the prompt, ([0-9]+) in decode/faults \1 + \2/')
  took=$(grep -oE 'ple resident: .* read in [0-9.]+ s' "$txt" | grep -oE '[0-9.]+ s$')
  ids=$(grep -E '^[0-9]+(,[0-9]+)*$' "$txt" | md5sum | cut -c1-8)
  label="as is"; [ "$res" = 1 ] && label="resident (load ${took:-?})"
  note=; [ "$rc" = 3 ] && note="  [THROTTLED / off the pin]"
  [ "$rc" != 0 ] && [ "$rc" != 3 ] && note="  [FAILED rc=$rc: $(tail -3 "$txt" | cut -c1-300)]"
  say "$(printf '%s  %-22s %s  %s  ids %s%s' "$i" "$label" "$line" "$faults" "$ids" "$note")"
done
say "$(free -h | awk '/^Mem:/{print "after: buff/cache " $6 ", available " $7} /^Swap:/{print "swap used " $3}' | tr '\n' ' ')"
echo
echo "----- paste from here -----"
cat "$sum"
