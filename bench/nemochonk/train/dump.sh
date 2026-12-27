#!/usr/bin/env bash
# dump.sh SEQS OUT: hidden states of texts, on whole cards 1 and 2 (the server must be off)
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; rm -f $2.h $2.t; U=$(mktemp); cp runs/uses-frozen.f32 $U
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_USES=$U bin/nemo_dump.v1 $1 $2 $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -v '^\[nemo\]'; rm -f $U; ls -la $2.h $2.t
