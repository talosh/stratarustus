#!/usr/bin/env bash
# the same windows over and over, experts staying where they are: same.sh SUFFIX ROUNDS [TEXT]
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
WM_NEMO_STEAL=${STEAL:-0} WM_NEMO_GAIN=${GAIN:-1e9} WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --ctx 16384 --same $2 --ids "$(sed -n "${3:-1}p" runs/yield.ids | cut -d' ' -f2- | cut -d, -f1-${LEN:-400})" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|rounds of|off by|farthest|rror|panic'
