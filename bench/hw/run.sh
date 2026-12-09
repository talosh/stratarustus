#!/usr/bin/env bash
# M0.2 hardware suite. Usage: bench/hw/run.sh [--quick] [--sustain SECS]
# Writes bench/runs/hw-<date>/{inventory/*.txt, cpu_hw.json, gpu_hw.json, sustain.json, sustain-gpu.csv}.
# Needs both GPUs idle and the machine otherwise quiet. lspci -vv capability details need root (sudo -n, if available).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
QUICK=""; SUSTAIN=600
while [ $# -gt 0 ]; do case "$1" in --quick) QUICK=--quick; SUSTAIN=60 ;; --sustain) SUSTAIN=$2; shift ;; esac; shift; done
OUT="$ROOT/bench/runs/hw-$(date +%Y%m%d-%H%M)${QUICK:+-quick}"; B="$HERE/build"
mkdir -p "$OUT/inventory" "$B"
nvcc=${NVCC:-/usr/local/cuda-12.9/bin/nvcc}
"$nvcc" -O3 -arch=sm_61 -std=c++17 -o "$B/gpu_hw" "$HERE/gpu_hw.cu"
gcc -O2 -march=westmere -pthread -o "$B/cpu_hw" "$HERE/cpu_hw.c"
gcc -O2 -march=westmere -pthread -o "$B/numa_probe" "$HERE/numa_probe.c"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>300' | wc -l)
[ "$busy" = 0 ] || { echo "GPUs busy; aborting"; exit 3; }
I="$OUT/inventory"
{ uname -a; cat /etc/os-release; } > "$I/os.txt"
lscpu > "$I/lscpu.txt"; lscpu -e > "$I/lscpu-e.txt"; numactl --hardware > "$I/numactl.txt" 2>&1 || true
grep -m1 flags /proc/cpuinfo > "$I/cpuflags.txt"; free -m > "$I/free.txt"
nvidia-smi -q > "$I/nvidia-smi-q.txt"; nvidia-smi topo -m > "$I/nvidia-topo.txt"
"$nvcc" --version > "$I/nvcc.txt"
for b in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader); do
  b=${b#00000000:}; (sudo -n lspci -vv -s "$b" 2>/dev/null || lspci -vv -s "$b") > "$I/lspci-$b.txt"
  # the upstream bridge too (link width/speed on the slot side)
  br=$(basename "$(dirname "$(readlink -f /sys/bus/pci/devices/0000:${b,,})")"); (sudo -n lspci -vv -s "$br" 2>/dev/null || lspci -vv -s "$br") > "$I/lspci-bridge-$br.txt"
done
# public repo: redact serials / UUIDs / part numbers from the inventory
for f in "$I"/*.txt; do sed -i -E 's/^(\s*(Serial Number|GPU UUID|Board Part Number|Device Serial Number|Chassis Serial Number|Module ID|GPU Part Number)\s*:).*/\1 [redacted]/' "$f"; done
echo "cpu_hw ..."; "$B/cpu_hw" $QUICK > "$OUT/cpu_hw.json"
echo "gpu_hw ..."; "$B/gpu_hw" $QUICK > "$OUT/gpu_hw.json"
echo "numa_probe ..."
if sudo -n true 2>/dev/null; then sudo -n "$B/numa_probe" ${QUICK:+8 500} > "$OUT/numa_probe.json"; else echo "numa_probe skipped (needs root for pagemap PFNs)"; fi
[ "$SUSTAIN" = 0 ] && { echo "$OUT"; exit 0; }
echo "sustain ${SUSTAIN}s ..."
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,fan.speed,clocks_throttle_reasons.active,pcie.link.gen.current \
  --format=csv,noheader -l 5 > "$OUT/sustain-gpu.csv" & SMI=$!
"$B/gpu_hw" --sustain "$SUSTAIN" > "$OUT/sustain.json"; kill $SMI
echo "$OUT"
