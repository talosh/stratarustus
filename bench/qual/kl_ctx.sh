#!/usr/bin/env bash
# Q6F-N: long-context numerical qualification. For each fixture and precision config: chunked prefill of all but the
# last K+1 tokens, K teacher-forced decode rows (ref-forward --score-tail), logits to $OUT (large: K x vocab x 4 B per run,
# outside Git). Then KL / top-1 / top-5 of each config against the exact config, and of production against each
# single-switch variant (the cost of that switch alone).
# usage: bench/qual/kl_ctx.sh <out dir (outside Git)> <summary file> <K> <fixtures...>
#   BIN (default target/release/strata-wm), MD (model dir), CONFIGS (default "prod exact kv32 qsa32 act32")
set -euo pipefail
out=$1; summ=$2; k=$3; shift 3
BIN=${BIN:-target/release/strata-wm}
MD=${MD:?model dir}
CONFIGS=${CONFIGS:-prod exact kv32 qsa32 act32}
PY=upstream/.venv/bin/python
env_for() {
  # PP: CFG_<name>="ENV=val ..." defines (or overrides) a config by name
  local v="CFG_$1"; [ -n "${!v:-}" ] && { echo "${!v}"; return; }
  case $1 in
    prod) echo "" ;;
    exact) echo "WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32" ;;
    kv32) echo "WM_KV=f32" ;;
    qsa32) echo "WM_QSA_COMP=f32" ;;
    act32) echo "WM_ACT=f32" ;;
    a32kv16) echo "WM_ACT=f32 WM_QSA_COMP=f32" ;;   # f16 KV alone (f32 activations, f32 QSA keys)
    a32qs16) echo "WM_ACT=f32 WM_KV=f32" ;;         # f16 QSA keys alone
    x2) echo "WM_ACT=x2" ;;                          # two-plane int8 activations everywhere
    x3) echo "WM_ACT=x3" ;;
    win) echo "WM_PREFILL=window" ;;                 # int8, window prefill (the path x2 / x3 / f32 take on RC2)
    *) echo "unknown config $1" >&2; exit 2 ;;
  esac
}
mkdir -p "$out"
{ echo "binary: $(sha256sum "$BIN")"; echo "K: $k"; echo "configs: $CONFIGS"; } > "$summ"
for f in "$@"; do
  name=$(basename "$f" .tokens)
  n=$(awk -F, '{print NF}' "$f")
  for c in $CONFIGS; do
    d="$out/$name/$c"
    [ -s "$d/logits.bin" ] && continue
    mkdir -p "$d"
    echo "== $name ($n tokens) $c" >&2
    env WM_Q8_PLANES=1 WM_GRAPH=1 WM_MAX_CTX=$((n + 64)) $(env_for "$c") \
      nice flock "${GPU_LOCK:?set GPU_LOCK}" "$BIN" ref-forward "$d" --gpus 0,1 --tp --no-taps --score-tail "$k" \
      --tokens-file "$f" "$MD/trunk40-UD-Q6_K_XL.gguf" "$MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" > "$d/log" 2>&1 \
      || { echo "FAIL $name $c" | tee -a "$summ"; tail -3 "$d/log" >&2; rm -f "$d/logits.bin"; }
  done
  echo "### $name ($n tokens) [configs: $CONFIGS]" >> "$summ"
  for pair in "exact prod" "exact kv32" "exact qsa32" "exact act32" "kv32 prod" "qsa32 prod" "act32 prod" \
              "exact a32kv16" "exact a32qs16" "exact x2" "exact x3"; do
    set -- $pair
    [ -s "$out/$name/$1/logits.bin" ] && [ -s "$out/$name/$2/logits.bin" ] || continue
    echo "-- ref $1 vs $2" >> "$summ"
    $PY bench/oracle/kl.py "$out/$name/$1" "$out/$name/$2" 2>&1 | tail -4 | sed "s|$out/||g" >> "$summ"
  done
done
