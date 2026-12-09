#!/bin/bash
# M1 sweep 2: the last audit-table flags (E022–E024), on the B2 config. Prefill cases only (the flags only touch the prompt path)
# plus one decode case to catch side effects.
set -e
cd "$(dirname "$0")/../.."
B=bench/configs/b2-q6-2x.json
CASES='prefill2k$|prefill8k|prefill32k|decode512@8k' BLOCKS=2 bench/m1/arms.sh e022 $B base='{}' \
  pipe1='{"args_set":{"--prefill-pipe":"1"}}' densef32='{"env":{"STRATA_DENSE_F32":"1"}}' overlap='{"env":{"STRATA_SPLIT_OVERLAP":"1"}}'
echo "SWEEP2 DONE"
