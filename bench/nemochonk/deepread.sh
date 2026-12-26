#!/usr/bin/env bash
# what a request adds to a long conversation: FROM tokens read, then pieces of 256 .. 4096, three times: deepread.sh SUFFIX FROM
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp); trap 'rm -f $U $I' EXIT; cp runs/uses-frozen.f32 $U; S=256,512,1024,2048,4096
cut -d, -f1-$(($2 + 23809)) runs/deep131072.ids > $I
WM_PARTS=$2,$S,$S,$S WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${CARD:-16384} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --ctx 131072 --read 4096 --rounds 1 --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|^  from|rror|panic|room for'
