#!/usr/bin/env bash
# M0.5 baseline B1: brief section-20 suite on the reference engine, Q6 2x and Q8 2x, 3 reps (cases interleaved per rep).
# Then one profiling arm per model with STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 (not used for speed numbers).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=upstream/.venv/bin/python; R=bench/runs/m0-baseline-$(date +%Y%m%d)
for m in q6 q8; do
  $PY bench/ref/run.py --config bench/configs/ref-$m-2x.json --suite suite --reps 3 --out $R/$m-2x
  $PY bench/ref/run.py --config bench/configs/ref-$m-2x.json --suite suite --cases 'decode512$|decode2048|code|prefill32k' \
      --env STRATA_DECODE_TIMING=1 --env STRATA_VERIFY_PROFILE=1 --env STRATA_PREFILL_TIMING=1 --out $R/$m-2x-profile
done
echo "$R"
