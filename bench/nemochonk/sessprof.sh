#!/usr/bin/env bash
# profile of a session's steps behind the first one: sessprof.sh SUFFIX NAME STEPS -> scratch/NAME.sqlite
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9
[ "$AS" = 5000 ] && . scratch/as5000.sh
WM_PROFILE=1 timeout 200 /usr/local/cuda-12.9/bin/nsys profile -t cuda -s none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o scratch/$2 bin/nemo_run.$1 --uses $U --ctx ${CTX:-144384} --turn ${FROM:-16384} --steps ${3:-256:64,256:64,512:64} --rounds 1 --drafts 5 --ids @runs/deep131072.ids $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|^  step|rror|panic' | cut -c1-300
/usr/local/cuda-12.9/bin/nsys export --type sqlite --force-overwrite true -o scratch/$2.sqlite scratch/$2.nsys-rep > /dev/null 2>&1; ls -la scratch/$2.sqlite | cut -c20-
