#!/usr/bin/env bash
# P40 test guard (branch p40, docs/p40/HANDOVER.md). Every P40 test runs at the owner's test pin:
# application clocks MEM 3615 / SM 1366 MHz, which keeps the card below its thermal throttle, so runs are comparable.
# Production is NOT pinned. Exit 0 only if the pin is in place; `--apply` sets it first (needs sudo).
# The pin is lost on reboot and on driver reload or reinstall.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
idx=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '$2 ~ /P40/ {print $1; exit}')
[ -n "$idx" ] || { echo "pin_check: no Tesla P40 found" >&2; exit 2; }
if [ "${1:-}" = "--apply" ]; then
  sudo nvidia-smi -i "$idx" -pm 1 >/dev/null
  sudo nvidia-smi -i "$idx" -ac 3615,1366 >/dev/null
fi
read -r gfx mem pm < <(nvidia-smi -i "$idx" --query-gpu=clocks.applications.graphics,clocks.applications.memory,persistence_mode \
  --format=csv,noheader,nounits | tr -d ',')
if [ "$gfx" != 1366 ] || [ "$mem" != 3615 ]; then
  echo "pin_check: P40 (gpu $idx) application clocks are $mem/$gfx MHz, not 3615/1366 (run with --apply)" >&2
  exit 1
fi
echo "pin_check: P40 gpu $idx pinned 3615/1366 MHz, persistence $pm"
