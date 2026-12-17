#!/usr/bin/env bash
# P019 on the P40: where the time of a 1,900-token prompt goes (nvprof around the prompt only, one run).
#   bench/p40/p019.sh <model dir>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,3p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
run=bench/runs/p40-p019-profile-$(date +%Y%m%d-%H%M)
mkdir -p "$run/raw"
csv=$PWD/$run/raw/nvprof.csv
cat > "$run/raw/bin.sh" <<SH
#!/bin/sh
exec /usr/local/cuda-12.9/bin/nvprof --profile-from-start off --unified-memory-profiling off \
  --print-gpu-summary --csv --normalized-time-unit ms --log-file "$csv" "$PWD/target/p40/release/strata-wm" "\$@"
SH
chmod +x "$run/raw/bin.sh"
rc=0
BIN=$run/raw/bin.sh WM_PROFILE_PREFILL=1 WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
  bench/p40/run.sh "$run" prof generate --tp --gpus '{gpu}' --tokens-file bench/m5/prompts/ctx-1900.ids --max-new 1 \
  --expert-vram 17.5 --expert-ram 8.6 --expert-fixed 0.93 --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt \
  "$trunk" "$ple" >/dev/null || rc=$?
echo
echo "----- paste from here -----"
echo "profile  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')  rc $rc"
grep -E '^(prompt [0-9]|\[pf\])' "$run/prof.txt"
python3 bench/p40/nvprof_summary.py "$csv"
