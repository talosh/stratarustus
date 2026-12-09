#!/usr/bin/env bash
# M1 sweep 1 on the B2 base (spec 4 + min-p 0.5): E016 CPU prefill share, E017 split MTP batch, E018 pipeline windows, E019 layer split K.
set -uo pipefail
cd "$(dirname "$0")/../.."
B=bench/configs/b2-q6-2x.json
CASES='prefill512|prefill2k$|prefill8k|decode512$|code' BLOCKS=3 bench/m1/arms.sh e016 $B base='{}' cpushare0='{"env":{"STRATA_PREFILL_CPU_SHARE":"0"}}'
CASES='prefill2k$|prefill8k|prefill32k|decode512@8k' BLOCKS=3 bench/m1/arms.sh e017 $B base='{}' mtpbatch='{"env":{"STRATA_SPLIT_MTP_BATCH":"1"}}'
CASES='decode512$|decode2048|code|reason|json' BLOCKS=3 bench/m1/arms.sh e018 $B base='{}' pw0='{"args_set":{"--pipeline-windows":"0"}}'
CASES='decode512$|decode2048|code|json|prefill8k' BLOCKS=2 bench/m1/arms.sh e019 $B base='{}' k19='{"layer_split":"19"}' k20='{"layer_split":"20"}' k22='{"layer_split":"22"}' k23='{"layer_split":"23"}'
echo SWEEP1 DONE
