#!/usr/bin/env bash
# P025 on the P40: verify windows on one card with streamed experts, against serial decoding. `window-test` checks that
# every window row's logits are bit-identical to a serial step, that rolled-back windows leave the serial state, and times
# windows of 1..8 rows against the same number of serial steps. Two prompts: 12 tokens, and 2,600 (past the dense 2,048).
#   bench/p40/p025.sh <model dir>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,6p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
run=bench/runs/p40-p025-windows-$(date +%Y%m%d-%H%M)
mkdir -p "$run/raw"
python3 - "$run/raw/prompt-2600.ids" <<'PY'
import gzip, json, sys
d = json.load(gzip.open("bench/p40/needle-ids.json.gz"))
open(sys.argv[1], "w").write(",".join(map(str, [d["bos"]] + d["hay"][:2599])))
PY
rc=0
for n in short long; do
  extra=(); [ $n = long ] && extra=(--tokens-file "$run/raw/prompt-2600.ids")
  WM_MAX_CTX=4096 WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
    bench/p40/run.sh "$run" "win-$n" window-test --gpus '{gpu}' "${extra[@]}" \
    --expert-vram 17.32 --expert-ram 8.3 --expert-fixed 0.9625 \
    --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt "$trunk" "$ple" >/dev/null || rc=$?
done
{
  echo "windows on one card  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')"
  for n in short long; do
    echo "--- $n prompt"
    grep -E '^(prompt:|window vs serial|rollback|T=[0-9]|row .*(NOT|differs|window greedy)|Error|error|panicked)' "$run/win-$n.txt" | cut -c1-300 | head -40
  done
  echo "exit code $rc"
} | tee "$run/summary.txt" | sed '1i ----- paste from here -----'
