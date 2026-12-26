#!/usr/bin/env bash
# two versions in turn on a 32K text: ab.sh OLD NEW [CHUNKS] ; AS=5000: as two RTX 5000s
cd /nvme/strata-nemochonk; export W=120 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9 WM_NEMO_COST=${COST:-40:20:190} W=120; [ "$AS" = 5000 ] && . scratch/as5000.sh && export LIMIT=80
for X in $1 $2 ${REST-$2 $1}; do echo "$X: $(bin/longread.sh $X 32768 ${3:-4096,8192,16384} 2>&1 | grep round | grep -oE '[0-9.]+ t/s' | tr '\n' ' ')"; done
