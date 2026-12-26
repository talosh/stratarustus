#!/usr/bin/env bash
# a 115,932-token text read at 16 GB a card without NVLink, timed every 16K: deep.sh SUFFIX [ROUNDS]; NSYS=name: with a profile
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; P=()
[ -n "$NSYS" ] && P=(/usr/local/cuda-12.9/bin/nsys profile -t cuda -s none --cpuctxsw=none --force-overwrite true -o scratch/$NSYS)
WM_PARTS=${PARTS:-16384} WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 "${P[@]}" bin/nemo_run.$1 --uses $U --ctx 131072 --read 4096 --rounds ${2:-1} --ids @runs/${TEXT:-deep131072}.ids $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -E 't/s|rror|panic|experts in VRAM'
