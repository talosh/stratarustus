#!/usr/bin/env bash
# Audit x86-64 release code for VEX/EVEX encodings, including instructions
# with only general-purpose registers (e.g. BMI2) or no operands (vzeroupper).
set -euo pipefail
cd "$(dirname "$0")/.."
bad=0
for b in target/release/strata-wm "$@"; do
  [ -f "$b" ] || { echo "missing $b (cargo build --release first)"; exit 2; }
  if ! n=$(objdump -d -w --insn-width=16 -m i386:x86-64 "$b" | awk '
    /^[[:space:]]*[[:xdigit:]]+:[[:space:]]+[[:xdigit:]][[:xdigit:]] / {
      # Skip leading legacy prefixes (e.g. a segment or address-size override).
      i = 2
      while ($i ~ /^(26|2e|36|3e|64|65|66|67|f0|f2|f3)$/) i++
      if ($i ~ /^(c4|c5|62)$/) count++
      instructions++
    }
    END {
      if (!instructions) exit 2
      print count + 0
    }
  '); then
    echo "$b: could not audit x86-64 instructions" >&2
    exit 2
  fi
  echo "$b: $n VEX/EVEX instructions"
  [ "$n" -eq 0 ] || bad=1
done
exit "$bad"
