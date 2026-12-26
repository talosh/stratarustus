#!/usr/bin/env bash
# prompts of the first N tokens of a 4K text, read under several settings in turn: short.sh "N N .." "SETTING,SETTING,.." ROUNDS
cd /nvme/strata-nemochonk; IDS=$(tr '\n' ',' < runs/read4096${TEXT:-a}.ids | sed 's/,$//;s/ /,/g'); A=(); U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
for n in $1; do A+=(--ids "$(echo $IDS | cut -d, -f1-$((n + 1)))"); done
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NVLINK=0 WM_NEMO_CARD_MIB=16384 timeout 110 ${NEMO_BIN:-target/release/examples/nemo_run} \
  --uses $U --read 4096 --sweep "$2" --rounds ${3:-2} "${A[@]}" models/unsloth-q8kxl/NemoChonk*.gguf models/unsloth-q8kxl/mtp-*.gguf 2>&1 | grep -E '^\[read\]|^round|rror|panick'
