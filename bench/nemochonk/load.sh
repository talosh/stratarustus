#!/usr/bin/env bash
# loads the engine once (makes or reuses the packed experts) and says where they lie: load.sh SUFFIX [0: leave them where they fall]
cd /nvme/strata-nemochonk; K=/dev/shm/nemo-q8kxl.experts U=$(mktemp) M=models/unsloth-q8kxl; cp runs/uses-frozen.f32 $U
/usr/bin/time -f "%e s in all, swapped out before $(awk '/pswpout/{print $2}' /proc/vmstat)" env WM_NEMO_PLACE=${2:-1} WM_NEMO_KEEP=$K WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --gen 16 --drafts 2 --rounds 1 --ids "$(head -1 runs/prompts.ids | cut -d' ' -f2)" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E 'in slow RAM|GiB of RAM|loaded|in all|rror|panic' | cut -c1-240
echo "swapped out after $(awk '/pswpout/{print $2}' /proc/vmstat)"; sudo -n scratch/where $K | tail -1; bin/ram_check $K | cut -c1-240
