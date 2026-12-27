#!/usr/bin/env bash
# NM111: the experts where they fall (0), the same file then with slow units moved (1), and the version with pieces of 2 MB (p5), in turn
cd /nvme/strata-nemochonk; K=/dev/shm/nemo-q8kxl.experts
one() { # SUFFIX PLACE fresh?
  [ "$3" = fresh ] && { rm -f $K; cat /nvme/stratarustus-data/models/qwen4-35b-a3b/*.gguf models/*.strata 2>/dev/null | head -c 80G > /dev/null; }
  echo "== $1 place $2 $3"
  export WM_NEMO_PLACE=$2; U=$(mktemp); cp runs/uses-frozen.f32 $U
  /usr/bin/time -f "%e s in all" env RAM_DEBUG=1 WM_NEMO_KEEP=$K WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$1 --uses $U --gen 16 --drafts 2 --rounds 1 --ids "$(head -1 runs/prompts.ids | cut -d' ' -f2)" models/unsloth-q8kxl/NemoChonk*-0000?-of-00002.gguf models/unsloth-q8kxl/mtp-*.gguf 2>&1 | grep -E "RAM|in all" | cut -c1-230
  for r in 1 2 3; do build-mem/filebw $K 800 12 | tail -1; done; sudo -n scratch/where $K | tail -1
  scratch/swp.sh $1 scratch/place.log 4 "WM_X=1" > /dev/null; sed 's/\[.*\]//' scratch/place.log | cut -c1-240
  bin/deepsession.sh $1 "WM_X=1" 2 | tail -1 | cut -c1-260
}
one p6 0 fresh; one p6 1
echo END
