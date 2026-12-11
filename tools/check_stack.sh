#!/bin/bash
# V6: the largest per-thread stack frame of any kernel must stay below the runtime stack limit (WM_STACK, default 256 B).
set -e
CO=${CUOBJDUMP:-$(command -v cuobjdump || ls /usr/local/cuda*/bin/cuobjdump | head -1)}
A=$(ls -t target/release/build/wm-cuda-*/out/libwmcuda.a | head -1)
max=$($CO --dump-resource-usage "$A" | grep -o "STACK:[0-9]*" | cut -d: -f2 | sort -n | tail -1)
echo "largest kernel stack frame: ${max} B (limit ${WM_STACK:-256} B)"
[ "$max" -le "${WM_STACK:-256}" ]
