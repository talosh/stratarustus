#!/usr/bin/env bash
# P020 on the P40: how much of a 1,900-token prompt is waiting for PLE table rows from disk (6 runs, interleaved).
#   bench/p40/p020.sh <model dir>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,3p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
run=bench/runs/p40-p020-ple-$(date +%Y%m%d-%H%M)
mkdir -p "$run"
sum=$run/summary.txt
say() { echo "$*" | tee -a "$sum"; }
say "ple  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')"
real=$(readlink -f "$ple")
say "PLE file on: $(df --output=fstype,source "$real" | tail -1)"
if [ "$(df --output=fstype "$real" | tail -1)" = zfs ]; then
  ds=$(df --output=source "$real" | tail -1)
  say "$(zfs get -H -o property,value recordsize,compression,primarycache "$ds" 2>&1 | tr '\t\n' '= ')"
fi
for r in 1 2 3; do
  order=(0 1); (( r % 2 )) || order=(1 0)
  for warm in "${order[@]}"; do
    name=warm$warm-$r rc=0
    WM_PLE_WARM=$warm WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
      bench/p40/run.sh "$run" "$name" generate --tp --gpus '{gpu}' --tokens-file bench/m5/prompts/ctx-1900.ids --max-new 32 \
      --expert-vram 17.5 --expert-ram 8.6 --expert-fixed 0.93 --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt \
      "$trunk" "$ple" >/dev/null || rc=$?
    txt=$run/$name.txt
    line=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/^prompt ([0-9]+) tokens in ([0-9.]+) s \(([0-9.]+) t\/s.*median ([0-9.]+) ms.*/prompt \2 s  \3 t\/s  decode \4 ms/')
    rows=$(grep -oE 'ple warm: .* read in [0-9.]+ s' "$txt" | grep -oE '[0-9.]+ s$')
    ids=$(grep -E '^[0-9]+(,[0-9]+)*$' "$txt" | md5sum | cut -c1-8)
    label="as is"; [ "$warm" = 1 ] && label="rows read first (took ${rows:-?})"
    note=; [ "$rc" = 3 ] && note="  [THROTTLED / off the pin]"
    [ "$rc" != 0 ] && [ "$rc" != 3 ] && note="  [FAILED rc=$rc: $(tail -3 "$txt" | cut -c1-300)]"
    say "$(printf '%s  %-30s %s  ids %s%s' "$r" "$label" "$line" "$ids" "$note")"
  done
done
echo
echo "----- paste from here -----"
cat "$sum"
