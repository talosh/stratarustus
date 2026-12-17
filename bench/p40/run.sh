#!/usr/bin/env bash
# One pinned P40 run of strata-wm with telemetry.
# usage: [WM_...=v] bench/p40/run.sh <run dir> <name> <strata-wm args...>     ({out} in the args = <run dir>/raw/<name>)
# Writes <run dir>/<name>.{txt,gpu.csv,ram.txt}; dumps go to <run dir>/raw/<name>/ (not in Git).
# Exit 3 if the clock left 1366 MHz under load or a thermal / power slowdown was reported: such a timing is unverified.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=$1 name=$2; shift 2
bench/p40/pin_check.sh >/dev/null
export CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
idx=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '$2 ~ /P40/ {print $1; exit}')
# only the P40 is visible to the run (CUDA opens a context on every card it can see), so it is device 0 there
export CUDA_VISIBLE_DEVICES=$idx
out=$run/raw/$name; mkdir -p "$out"
args=(); for a in "$@"; do a=${a//\{out\}/$out}; args+=("${a//\{gpu\}/0}"); done
nvidia-smi -i "$idx" --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks_event_reasons.active,pcie.link.gen.current \
  --format=csv,nounits -lms 500 > "$run/$name.gpu.csv" & smi=$!
( while sleep 1; do awk '/^(MemAvailable|Cached|SwapFree|Mlocked|Unevictable)/{printf "%s%d ", $1, $2/1024} END{print ""}' /proc/meminfo; done ) > "$run/$name.ram.txt" & ram=$!
trap 'kill $smi $ram 2>/dev/null || true' EXIT
rc=0
{ echo "env: $(env | grep '^WM_' | sort | tr '\n' ' ')"; echo "args: $(printf '%s ' "${args[@]}" | sed 's#/[^ ]*/##g')"
  /usr/bin/time -f 'wall %e s, user %U s, sys %S s, max RSS %M KiB, major faults %F' "${BIN:-target/p40/release/strata-wm}" "${args[@]}"; } > "$run/$name.txt" 2>&1 || rc=$?
[ "$rc" = 0 ] || { tail -5 "$run/$name.txt"; exit "$rc"; }
# samples at 20%+ utilisation count as load; thermal / power-brake / power-cap bits: 0x04 0x08 0x20 0x40 0x80
python3 - "$run/$name.gpu.csv" <<'PY' | tee -a "$run/$name.txt"
import sys
r = [[c.strip() for c in l.split(',')] for l in open(sys.argv[1]).read().splitlines()[1:] if l.count(',') == 7]
load = [x for x in r if int(x[5]) >= 20]
bad = [x for x in load if int(x[1]) != 1366 or int(x[6], 16) & 0xEC]
print('telemetry: %d samples, %d under load, %d off the pin or throttled; SM %s MHz, max %s C, max %.0f W, peak %s MiB, PCIe gen %s' % (
    len(r), len(load), len(bad), sorted({x[1] for x in load}), max(int(x[2]) for x in r), max(float(x[3]) for x in r), max(int(x[4]) for x in r), sorted({x[7] for x in load})))
sys.exit(3 if bad else 0)
PY
