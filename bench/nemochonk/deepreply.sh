#!/usr/bin/env bash
# replies far into a conversation: FROM tokens of the long text read, then the next 1,300 in windows with two drafts: deepreply.sh SUFFIX FROM
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp); trap 'rm -f $U $I' EXIT; cp runs/uses-frozen.f32 $U; cut -d, -f1-$(($2 + 1300)) runs/deep131072.ids > $I
WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --ctx 131072 --after $2 --drafts ${DRAFTS:-5} --rows ${ROWS:-0,0} --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E '^round|^ *text|rror|panic|room for'
