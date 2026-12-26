#!/usr/bin/env bash
# a long text read in chunks of each length in turn: longread.sh SUFFIX LENGTH CHUNK[,CHUNK..] [FROM] (FROM = first token of the text to use)
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp); trap 'rm -f $U $I' EXIT; cp runs/uses-frozen.f32 $U
F=${4:-0}; cut -d, -f$((F + 1))-$((F + $2)) runs/deep131072.ids > $I
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${CARD:-16384} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=${WM_NEMO_MARGIN_MIB:-320} WM_NEMO_CUTS=0.4,0.9
timeout ${LIMIT:-110} bin/nemo_run.$1 --uses $U --ctx ${CTX:-$(($2 + 1024))} --read $3 --rounds ${ROUNDS:-1} --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|rror|panic|room for' | cut -c1-${W:-330}
