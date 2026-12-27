#!/usr/bin/env bash
# many short interleaved runs of two binaries: pairs.sh OLD NEW PAIRS OUT [as5000]; ms a window and t/s of the two fixed texts, medians and each pair
cd /nvme/strata-nemochonk; export WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9; [ "$5" = as5000 ] && . scratch/as5000.sh; : > $4
for i in $(seq $3); do for v in $([ $((i%2)) = 1 ] && echo $1 $2 || echo $2 $1); do echo "$v $(bash scratch/two_c.sh $v 5 --ctx ${CTX:-144384} 2>&1 | grep '^round')" >> $4; done; done; echo END >> $4
