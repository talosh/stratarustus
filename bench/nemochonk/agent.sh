#!/usr/bin/env bash
# nemo_run on 2x 16 GB without NVLink with the four agent prompts (code edits, JSON, tests): agent.sh ARGS
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; cp runs/uses-frozen.f32 scratch/uses.f32
P=(); while read -r n ids; do P+=(--ids "$ids"); done < runs/${IDS:-agent}.ids
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 exec ${NEMO_BIN:-target/release/examples/nemo_run} --uses scratch/uses.f32 --chunk 4096 "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf
