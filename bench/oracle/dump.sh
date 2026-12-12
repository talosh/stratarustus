#!/usr/bin/env bash
# Oracle dump (M2): run the reference engine in generate mode on fixed token ids, deterministic, one GPU,
# and write per-layer taps (STRATA_TAP_FILE), per-window logits (STRATA_LOGITS_DUMP) and routing to bench/oracle/out/<name>/ (gitignored: large).
# usage: bench/oracle/dump.sh <name> <config.json> <gpu> <max-new> <text | @file> [extra engine args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=$1; CFG=$2; GPU=$3; NEW=$4; TEXT=$5; shift 5
PY=upstream/.venv/bin/python
O=bench/oracle/out/$NAME; mkdir -p $O
TOKDIR=$($PY -c "import json,os,sys;print(json.loads(os.path.expandvars(open(sys.argv[1]).read()))['tokenizer'])" $CFG)
EXE=$($PY -c "import json,os,sys;print(json.loads(os.path.expandvars(open(sys.argv[1]).read()))['exe'])" $CFG)
mapfile -t ARGS < <($PY - "$CFG" <<'PYEOF'
import json, sys
import os
a = json.loads(os.path.expandvars(open(sys.argv[1]).read()))["args"]
# generate mode: drop serve-only and multi-window flags
drop = {"--pipeline-windows": 1, "--conversation-cache-mib": 1, "--layer-split": 1, "--kv-resident": 1, "--mtp": 1, "--prefill": 1}   # a native pack needs --spec T>=2: kept
out, i = [], 0
while i < len(a):
    if a[i] in drop:
        i += 1 + drop[a[i]]
        continue
    out.append(a[i]); i += 1
print("\n".join(out))
PYEOF
)
$PY bench/oracle/tok_ids.py "$TOKDIR" "$TEXT" > $O/tokens.txt
echo "tokens: $(tr ',' '\n' < $O/tokens.txt | wc -l)"
# deterministic settings (CORRECTNESS.md)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -n "${NODET:-}" ] || export STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=0   # NODET=1: default (fast) settings
for v in ${DET_DROP:-}; do unset "$v"; done   # DET_DROP="VAR ...": leave these at their defaults (bisection)
# the native q4lite path ignores --dump-layers/--dump-logits (needs --spec and the token graph): use the verifier's taps
export STRATA_TAP_FILE=$PWD/$O/taps.bin STRATA_TAP_LAYERS=${TAP_LAYERS:-$(seq -s, 0 38)} STRATA_LOGITS_DUMP=$PWD/$O/logits.bin
CUDA_VISIBLE_DEVICES=$GPU "$EXE" "${ARGS[@]}" --tokens-file $O/tokens.txt --max-new $NEW --greedy --prefill 512 \
  --dump-routing $O/routing.bin "$@" > $O/stdout.txt 2> $O/stderr.txt
tail -5 $O/stdout.txt
jq -n --arg exe "$EXE" --arg cfg "$CFG" --arg gpu "$GPU" --argjson new $NEW --arg extra "$*" \
  '{exe:$exe, config:$cfg, gpu:$gpu, max_new:$new, extra_args:$extra}' > $O/meta.json
ls -la $O
