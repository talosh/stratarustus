#!/usr/bin/env bash
# a prompt and the first 128 tokens of its reply, by chunk length: turn.sh SUFFIX LENGTHS CHUNKS [ARGS] ; AS=5000: as two RTX 5000s
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp); trap 'rm -f $U $I' EXIT; cp runs/uses-frozen.f32 $U; X=$1 L=$2 C=$3; shift 3
cut -d, -f1-${TEXT:-131072} runs/deep131072.ids > $I
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${CARD:-16384} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=${WM_NEMO_MARGIN_MIB:-320} WM_NEMO_CUTS=0.4,0.9 WM_NEMO_COST=${WM_NEMO_COST:-40:20:190}
[ "$AS" = 5000 ] && . scratch/as5000.sh
timeout ${LIMIT:-280} bin/nemo_run.$X --uses $U --ctx ${CTX:-144384} --drafts 5 --turn $L --read $C "$@" --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|rror|panic'
