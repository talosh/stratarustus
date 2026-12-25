#!/usr/bin/env bash
# run.sh while vram_stub.py leaves 16 GiB on each RTX 6000: stub16.sh LOG ARGS
H=$(cd "$(dirname "$0")" && pwd); L=$1; shift; T=$(mktemp)
LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 python3 "$H/vram_stub.py" --card-mib 16384 > "$T" 2>&1 & P=$!
trap 'kill $P 2>/dev/null; rm -f "$T"' EXIT
for _ in $(seq 40); do grep -q READY "$T" && break; kill -0 $P 2>/dev/null || break; sleep 0.5; done
grep -q READY "$T" || { cat "$T"; exit 1; }
"$H/run.sh" "$@" > "$L" 2>&1
