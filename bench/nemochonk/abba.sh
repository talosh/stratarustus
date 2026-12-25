#!/usr/bin/env bash
# replies at 16 GB of slots under several settings, interleaved, with the CPU clocks beside them: abba.sh "SETTINGS;SETTINGS;.." ARGS
cd /nvme/strata-nemochonk; S=/nvme/strata-nemochonk/scratch; IFS=';' read -ra SET <<< "$1"; shift
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384; python3 bin/warm.py >/dev/null
( while sleep 0.5; do echo "$(date +%s.%N | cut -c1-12) $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sort -n | awk '{a[NR]=$1/1000} END {printf "%d %d %d", a[1], a[int(NR/2)], a[NR]}')"; done ) > $S/clocks.txt & CL=$!
trap "kill $CL" EXIT
for s in "${SET[@]}"; do cp runs/uses-frozen.f32 $S/uses.f32; echo "== $s"; env $s timeout 100 bin/n5t.sh "$@" 2>&1 | grep --line-buffered -E 'reply|replies|rror|panick' | while read -r l; do echo "$(date +%s.%N | cut -c1-12) ${l}" | sed 's/of drafts taken//; s/of experts in VRAM//' | cut -c1-330; done; done
