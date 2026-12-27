#!/usr/bin/env bash
# two builds in turns on the recorded texts: binab.sh A B [PAIRS] (ROUNDS, SET="A=1 B=2"); every load is one line per round
cd /nvme/strata-nemochonk; for i in $(seq ${3:-2}); do for b in $([ $((i % 2)) = 1 ] && echo $1 $2 || echo $2 $1); do echo "== $b"; bin/force.sh $b ${ROUNDS:-2} "${SET:-WM_X=0}" | grep -E '^round|rror|panic' | cut -c1-260; done; done; echo END
