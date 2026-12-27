#!/usr/bin/env bash
# fixed texts (4 agent replies, 8 short ones, 2 long edits) through the engine's own windows: yield.sh SUFFIX ROWS [ARGS]; WM_YIELD=1 prints every window
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; B=$1 R=$2; shift 2; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; P=(); while read -r n ids; do P+=(--ids "$ids"); done < ${TEXTS:-runs/yield.ids}
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$B --uses $U --after ${AFTER:-822,1339,1230,1654,41,41,33,57,34,41,45,31,822,1339} --drafts 2 --rows $R "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|^ *text|^yield|^draft|rror|panic'
