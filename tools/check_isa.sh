#!/usr/bin/env bash
# Fails if any release binary contains AVX/AVX2/FMA/F16C/AVX-512 instructions (Westmere has SSE4.2 only; AGENTS.md).
set -euo pipefail
cd "$(dirname "$0")/.."
bad=0
for b in target/release/strata-wm "$@"; do
  [ -f "$b" ] || { echo "missing $b (cargo build --release first)"; exit 2; }
  n=$(objdump -d --no-show-raw-insn "$b" | grep -cE '\b(v[a-z0-9]+)\s+%[xyz]mm|%ymm|%zmm|\bvfmadd|\bvcvtph2ps' || true)
  echo "$b: $n AVX-class instructions"
  [ "$n" -eq 0 ] || bad=1
done
exit $bad
