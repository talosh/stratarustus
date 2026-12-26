#!/usr/bin/env bash
# profile of one 16K prompt read in chunks of CHUNK at 16 GB without NVLink: readprof16.sh NAME CHUNK (NEMO_BIN = program)
cd /nvme/strata-nemochonk; N=$1; S=scratch; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2
timeout 110 /usr/local/cuda-12.9/bin/nsys profile -t cuda -s none --cpuctxsw=none --force-overwrite true -o $S/$N ${NEMO_BIN:-target/release/examples/nemo_run} --uses $U --read $2 --rounds 1 --ids "$(cat runs/read16384a.ids)" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E 't/s|rror' | cut -c1-110
timeout 60 /usr/local/cuda-12.9/bin/nsys export --type sqlite --force-overwrite true -o $S/$N.sqlite $S/$N.nsys-rep >/dev/null 2>&1
