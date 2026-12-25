#!/usr/bin/env bash
# nemo_run on the two RTX 6000s with chonk.py's four prompts and the drafter: n5.sh ARGS (production must be off)
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl
P=(); while read -r n ids; do P+=(--ids "$ids"); done < <(head -4 runs/prompts.ids)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 exec ${NEMO_BIN:-target/release/examples/nemo_run} --uses /nvme/strata-nemochonk/scratch/uses.f32 "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf
