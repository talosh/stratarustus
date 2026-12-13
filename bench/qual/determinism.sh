#!/bin/bash
# T022: hash of every draft probability (and of the ids) over repeats of one prompt; all must be equal, also across builds
# that claim to be bitwise the same. Paged KV by default: it keeps both copy engines busy during the prompt.
# usage: MD=<model dir> GPU_LOCK=<file> determinism.sh <binary> <tokens file> <repeats> [ENV=val ...]
set -u
b=$1; f=$2; n=$3; shift 3
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
len=$(awk -F, '{print NF}' "$f"); W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
for r in $(seq "$n"); do
  env WM_Q8_PLANES=1 WM_GRAPH=1 WM_KV_STORAGE=paged WM_MAX_CTX=$((len + 512)) WM_MTP_LOG="$T/mtp" "$@" flock "$GPU_LOCK" \
    "$b" generate --gpus 0,1 --tp --tokens-file "$f" --max-new "${NEW:-8}" $W > "$T/ids" 2> "$T/log" || { tail -3 "$T/log"; exit 1; }
  echo "$(md5sum < "$T/mtp" | cut -c1-8) $(md5sum < "$T/ids" | cut -c1-8)"
done | sort | uniq -c | tee "$T/out"
[ "$(wc -l < "$T/out")" = 1 ] && echo "deterministic over $n runs" || { echo "NOT deterministic"; exit 1; }
