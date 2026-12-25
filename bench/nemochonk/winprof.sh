#!/usr/bin/env bash
# profile of replies (two drafts, 16 GB slot limit): winprof.sh NAME [ARGS]; WM_NVLINK=0 by default; result in the scratchpad
cd /nvme/strata-nemochonk; S=/nvme/strata-nemochonk/scratch; N=$1; shift; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U; M=models/unsloth-q8kxl
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=${WM_NVLINK:-0}; rm -f $S/$N.*
P=(); while read -r n ids; do P+=(--ids "$ids"); done < <(head -4 runs/prompts.ids)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 timeout 110 /usr/local/cuda-12.9/bin/nsys profile -t cuda -s none --cpuctxsw=none --cuda-graph-trace=node -o $S/$N ${NEMO_BIN:-target/release/examples/nemo_run} --uses $U --gen ${GEN:-96} --drafts 2 "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E 'replies|rror|panick|t/s' | cut -c1-220
cd $S; /usr/local/cuda-12.9/bin/nsys export --type sqlite --force-overwrite true -o $N.sqlite $N.nsys-rep >/dev/null 2>&1; ls -la $N.sqlite | cut -c20-
