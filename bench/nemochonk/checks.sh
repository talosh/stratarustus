#!/usr/bin/env bash
# correctness of a build, one after the other on cards 1 and 2: checks.sh SUFFIX [check] [agree] -> logs/checks.SUFFIX.log
cd /nvme/strata-nemochonk; X=$1; O=logs/checks.$X.log; shift; W="${*:-check agree}"; M=models/unsloth-q8kxl; export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=320
{ [[ $W == *check* ]] && { echo "== check 30"; IDS=agent1 NEMO_BIN=bin/nemo_run.$X WM_NEMO_CUTS=0.4,0.9 bin/agent.sh --check 30 2>&1 | grep -E 'worst|geometric|of 30|rror|panic' | cut -c1-300; }
  # the drafter must answer always: no cut
  [[ $W == *agree* ]] && for N in ${AGREE:-2000 4090}; do echo "== chunks of ${CHUNK:-4096} and half of that against windows, $N tokens"; U=$(mktemp); cp runs/uses-frozen.f32 $U; WM_NEMO_CUTS=0,0 timeout 110 bin/nemo_run.$X --uses $U --agree $N --chunk ${CHUNK:-4096} --ids "$(cat runs/read4096a.ids)" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -vE '^ids|^\[|^NemoChonk' | cut -c1-420; rm -f $U; done
  echo END; } > $O 2>&1
