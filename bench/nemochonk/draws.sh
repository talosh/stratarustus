#!/usr/bin/env bash
# replies drawn at temperature 1 with the drafter's best tokens and with drawn drafts, in turn: draws.sh SUFFIX ROUNDS [TOKENS] [SETS]; 12 prompts of yield.ids
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
mapfile -t P < <(python3 -I -c '
after=[822,1339,1230,1654,41,41,33,57,34,41,45,31]
for l,a in zip(open("/nvme/strata-nemochonk/runs/yield.ids"),after): print(",".join(l.split()[1].split(",")[:a+1]))'); A=(); for p in "${P[@]}"; do A+=(--ids "$p"); done
WM_NEMO_SAMPLE=${4:-1:64:1:0.005/1:64:1:0.005:d} WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --drafts 4 --rounds $2 --gen ${3:-500} "${A[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|rror|panic' | cut -c1-330
