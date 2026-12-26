#!/usr/bin/env bash
# fixed texts through windows of fixed rows on 2x 16 GB without NVLink: replay.sh SUFFIX [ARGS]; default --rows 0,4,8,16 (0: two drafts)
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; B=$1; shift; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; P=(); while read -r n ids; do P+=(--ids "$ids"); done < runs/forced.ids
[ $# = 0 ] && set -- --rows 0,4,8,16
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$B --uses $U --after 821,1338 --drafts 2 "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|rror|panic' | sed "s/^/$B /"
