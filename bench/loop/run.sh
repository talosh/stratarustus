#!/bin/bash
# PP-20: loop odds on the whole engine (both cards; production must be off). Each fixture under each setting,
# teacher-forced in production's phases: the prompt in prefill chunks, the thinking in decode rows
# (ref-forward --score-tail, as bench/qual/kl_ctx.sh), then bench/loop/loop_odds.py against the exact setting.
#
#   bench/loop/run.sh <dumps dir, outside Git> <results dir>
#   env: MD (model dir: trunk40-UD-Q6_K_XL.gguf + Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf), GPU_LOCK,
#        BIN (default target/release/strata-wm), PY (default upstream/.venv/bin/python),
#        CONFIGS (default "exact int8 split"; also x2f, x2), FIXTURES (default: all five)
# On the P5000 `bench/prec/ps.sh loops` calls this. On the RTX box, in an owner window with production off:
#   MD=<model dir> GPU_LOCK=<production's GPU lock> BIN=<the engine build to test> bench/loop/run.sh ...
# A run that fails is reported and left out; the others go on. Dumps are large (~0.4 GB per fixture and setting).
set -uo pipefail
cd "$(dirname "$0")/../.."
out=${1:?dumps dir}; res=${2:?results dir}
BIN=${BIN:-target/release/strata-wm}; PY=${PY:-upstream/.venv/bin/python}; F=bench/loop/fixtures
: "${MD:?model dir}" "${GPU_LOCK:?GPU lock file}"
CONFIGS=${CONFIGS:-exact int8 split}
FIXTURES=${FIXTURES:-loop-s exit-s loopexit-s loop-8k loop-32k}
env_for() {
  case $1 in
    exact) echo "WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32" ;;   # kl_ctx.sh's exact: f32 activations, KV and QSA keys
    int8)  echo "WM_PP_TAG=int8" ;;                         # the default arithmetic (the tag only names the run)
    split) echo "WM_ACT=x2f WM_ACT_PREFILL=x2" ;;
    x2f)   echo "WM_ACT=x2f" ;;
    x2)    echo "WM_ACT=x2" ;;
    *) return 1 ;;
  esac
}
for c in $CONFIGS; do env_for "$c" > /dev/null || { echo "unknown setting: $c"; exit 2; }; done
case " $CONFIGS " in *" exact "*) ;; *) echo "CONFIGS must include exact (the reference)"; exit 2;; esac
mkdir -p "$out" "$res"
{ date -u '+%F %T UTC'; echo "commit: $(git rev-parse HEAD)"; echo "binary: $(sha256sum "$BIN")"
  echo "configs: $CONFIGS"; echo "fixtures: $FIXTURES"; for c in $CONFIGS; do echo "  $c = $(env_for $c)"; done
  nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,memory.free --format=csv; } > "$res/config.txt"
: > "$res/runs.txt"
for f in $FIXTURES; do
  n=$(awk -F, '{print NF}' $F/$f.tokens)
  k=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['score_tail'])" $F/$f.json)
  for c in $CONFIGS; do
    d=$out/$f/$c
    [ -s "$d/logits.bin" ] && { echo "$f $c: kept from an earlier run" >> "$res/runs.txt"; continue; }
    mkdir -p "$d"; s=$(date +%s)
    echo "== $f ($n tokens, the last $k decoded) $c"
    if env WM_Q8_PLANES=1 WM_GRAPH=1 WM_MAX_CTX=$((n + 64)) $(env_for $c) nice flock "$GPU_LOCK" "$BIN" ref-forward "$d" \
         --gpus 0,1 --tp --no-taps --score-tail "$k" --tokens-file $F/$f.tokens \
         "$MD/trunk40-UD-Q6_K_XL.gguf" "$MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" > "$d/log" 2>&1 && [ -s "$d/logits.bin" ]; then
      echo "$f $c: ok, $(( $(date +%s) - s )) s" >> "$res/runs.txt"
    else
      echo "$f $c: FAILED (exit or no logits; last lines below)" >> "$res/runs.txt"; tail -3 "$d/log" | sed 's/^/    /' >> "$res/runs.txt"
      rm -f "$d/logits.bin"
    fi
  done
done
cat "$res/runs.txt"
others=$(echo $CONFIGS | tr ' ' '\n' | grep -v '^exact$' | paste -sd,)
"$PY" bench/loop/loop_odds.py $F "$out" --ref exact --configs "$others" --fixtures "${FIXTURES// /,}" --per-sentence \
  > "$res/verdict.txt" 2>&1 || echo "loop_odds.py failed (see $res/verdict.txt)" >> "$res/verdict.txt"
grep -E '^(>>>|loop-s:|exit-s:|loopexit-s:|loop-8k:|loop-32k:)' "$res/verdict.txt"
