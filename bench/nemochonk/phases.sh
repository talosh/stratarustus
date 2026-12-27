#!/usr/bin/env bash
# a run with the time before each line, and the kernel's memory work beside it every 5 s: phases.sh SUFFIX ARGS..
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -rf $U $D; kill $W 2>/dev/null' EXIT; cp runs/uses-frozen.f32 $U; X=$1; shift
T0=$(date +%s.%N); D=$(mktemp -d)
( v() { awk -v n=$1 '$1==n{print $2}' /proc/vmstat; }; N=(pgmigrate_success compact_stall pswpin pswpout); p=($(for n in ${N[@]}; do v $n; done))
  while sleep 5; do q=($(for n in ${N[@]}; do v $n; done)); echo "$(date +%s.%N) mem: moved $(( (q[0]-p[0])/256 )) MB, $((q[1]-p[1])) allocations waited for that, swapped in $(( (q[2]-p[2])/256 )) and out $(( (q[3]-p[3])/256 )) MB; free $(awk '/MemFree/{print int($2/1024)}' /proc/meminfo) MB"; p=(${q[@]}); done ) > $D/mem.txt & W=$!
WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 bin/nemo_run.$X --uses $U "$@" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) ${l:0:200}"; done > $D/run.txt
sort -n $D/{mem,run}.txt | awk -v t0=$T0 '{printf "%6.1f ", $1-t0; $1=""; print}' | grep -v ' ids '
