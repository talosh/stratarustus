#!/usr/bin/env bash
# tr.sh CARD NAME SETS [key=value ..]: a training run on one card in the background, runs/NAME.log and NAME.pt
cd /nvme/strata-nemochonk/train; mkdir -p runs; export CUDA_DEVICE_ORDER=PCI_BUS_ID WM_CARDS=$1 NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=6; n=$2 s=$3; shift 3
unset CUDA_VISIBLE_DEVICES; setsid nohup /nvme/yolo/.venv/bin/python -B -W ignore ${TRAIN:-train2.py} runs/$n.pt $s "$@" > runs/$n.log 2>&1 & echo $! > runs/$n.pid
