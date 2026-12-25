#!/usr/bin/env bash
# profile of the second read of a 4K prompt: readprof.sh NAME; result in the scratchpad
cd /nvme/strata-nemochonk; S=${OUT:-/tmp}; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; M=models/unsloth-q8kxl
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384; rm -f $S/$1.*
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 timeout 150 /usr/local/cuda-12.9/bin/nsys profile -t cuda -s none --cpuctxsw=none -o $S/$1 target/release/examples/nemo_run --uses $U --read ${N:-4096} --rounds 2 --ids "$(cat runs/read4096a.ids)" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round' | cut -c1-60
cd $S; /usr/local/cuda-12.9/bin/nsys export --type sqlite --force-overwrite true -o $1.sqlite $1.nsys-rep >/dev/null 2>&1
