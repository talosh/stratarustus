#!/bin/bash
# kl.sh NEMO_KL TEXTS SETS: next-token distributions under each setting against the default
cd /mnt/StorageMedia/dev/stratarustus-seamless/bench/runs/ur5k48/raw; echo 0 > /dev/shm/wm-trial-kl; M=/mnt/ssd_cache/nemochonk
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_TRIAL=/dev/shm/wm-trial-kl $1 --texts $2 --sets "$3" $XO $M/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf $M/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf 2>&1 | grep --line-buffered -vE '^\[nemo\]'
