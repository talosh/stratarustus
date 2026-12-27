#!/usr/bin/env bash
# bench/serve/giveup_check.py on cards 1 and 2 as on two RTX 5000s' memory, with N other threads computing: giveup.sh SERVER [N] [ADDITIONS]; its last line: CLEAN, WRONG or CRASH
R=/nvme/strata-nemochonk; n=${2:-0}; h=; U=$(mktemp); cp $R/runs/uses-frozen.f32 $U; trap '[ -n "$h" ] && kill $h 2>/dev/null; rm -f $U' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NVLINK=0 WM_BG_CHUNK=4096 WM_BG_WIN_ROWS=0 WM_NEMO_CARD_MIB=${MIB:-16384} WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_USES=$U MODELS=$R/models/unsloth-q8kxl
[ $n -gt 0 ] && { $R/build-mem/hog $n 400 & h=$!; }
python3 /nvme/stratarustus-nemo/bench/serve/giveup_check.py $1 $R/runs/deep131072.ids ${3:-24}
