#!/bin/bash
# tl.sh NAME NEMO_RUN CHUNK [ENV=V..]: timeline of reading 24,576 tokens; NAME.sqlite
cd /mnt/StorageMedia/dev/stratarustus-seamless/bench/runs/ur5k48/raw; N=$1; B=$2; C=$3; shift 3; NS=$(which nsys || ls /usr/local/cuda-12.9/bin/nsys /opt/nvidia/nsight-systems*/*/bin/nsys 2>/dev/null | head -1); M=/mnt/ssd_cache/nemochonk
env LD_LIBRARY_PATH=${NVL-$DRV} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts "$@" $NS profile -t cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -o $N.nsys -f true $B --uses uses-test.f32 --read $C --rounds ${ROUNDS:-1} ${XO} --ids @${IDS:-ids-24k.txt} $M/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf $M/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf 2>&1 | grep -v "^\[nemo\]\|^ids\|^Collect\|^Generat\|^$" | cut -c1-330
$NS export --type sqlite -o $N.sqlite --force-overwrite true $N.nsys* > /dev/null 2>&1; rm -f $N.nsys*; ls -la $N.sqlite | cut -c20-90
