#!/usr/bin/env bash
# qrecq.sh NAME OUT: model and drafter at every position of the sampled texts, into runs/OUT.bin
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${MIB:-16384} WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2
rm -f runs/$2.bin; A=(); while read -r n ids; do A+=(--ids "$ids"); done < ${TEXTS:-runs/yield1.ids}
WM_QREC=runs/$2.bin bin/nemo_run.$1 --uses $U --after ${AFTER:-822,1339,1230,1654,41,41,33,57,34,41,45,31} --drafts 2 --rows 0 --rounds 1 "${A[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -vE '^\[nemo\]' | tail -3; ls -la runs/$2.bin
