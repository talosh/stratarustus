#!/usr/bin/env bash
# quality of settings against the default (both RTX 6000s, whole cards, NVLink: only for speed): kl.sh NAME 'SET;SET;..' [TEXTS]
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_SLOTS=${SLOTS:-10000}; python3 bin/warm.py > /dev/null
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 exec target/release/examples/nemo_kl --texts ${3:-runs/kl/texts.txt} --sets "$2" --dump runs/kl/$1.f32 $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep --line-buffered -vE '^\[nemo\]|nvlink' | tee runs/kl/$1.log
