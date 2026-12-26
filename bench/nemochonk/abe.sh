#!/usr/bin/env bash
# one version with two settings in turn on a 32K text: abe.sh VERSION "A=1 .." "B=2 .." [CHUNKS] ; AS=5000: as two RTX 5000s; ORDER="0 1 1 0"
cd /nvme/strata-nemochonk; export W=120 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9 WM_NEMO_COST=${COST:-40:20:190}; [ "$AS" = 5000 ] && . scratch/as5000.sh && export LIMIT=80
S=("$2" "$3"); for i in ${ORDER:-0 1 1 0}; do echo "$1 ${S[$i]}: $(env ${S[$i]} bin/longread.sh $1 32768 ${4:-4096,8192,16384} 2>&1 | grep round | grep -oE '[0-9.]+ t/s' | tr '\n' ' ')"; done
