#!/usr/bin/env bash
# nemo_run on both RTX 6000s with chonk.py's four prompts and the drafter, from the same expert use every time: run.sh ARGS (production must be off)
R=/nvme/strata-nemochonk; M=$R/models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f "$U"' EXIT
cp $R/runs/uses-frozen.f32 "$U"
P=(); while read -r _ ids; do P+=(--ids "$ids"); done < <(head -4 $R/runs/prompts.ids)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 $R/target/release/examples/nemo_run --uses "$U" "$@" "${P[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf
