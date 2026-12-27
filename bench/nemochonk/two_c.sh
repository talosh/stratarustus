#!/usr/bin/env bash
# the first two fixed texts, several --drafts limits in one load: two.sh SUFFIX "7,3,2" [ARGS]
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; B=$1 D=$2; shift 2; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; P=(); while read -r n ids; do P+=(--ids "$ids"); done < <(head -${TEXTS:-2} runs/yield.ids)
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${CARD:-16384} WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$B --uses $U --after 822,1339,1230,1654 --drafts $D --rows 0 --rounds 1 "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|^ *text|^draft|rror|panic|carve'
