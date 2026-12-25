#!/usr/bin/env bash
# prompt reading on cards held to 16 GiB by WM_NEMO_CARD_MIB, two texts in turn: read16.sh LENGTH ARGS
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; N=$1; shift; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=${CARD:-16384}
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 timeout ${LIMIT:-100} ${NEMO_BIN:-target/release/examples/nemo_run} --uses $U "$@" --ids "$(cat runs/read${N}a.ids)" --ids "$(cat runs/read${N}b.ids)" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1
