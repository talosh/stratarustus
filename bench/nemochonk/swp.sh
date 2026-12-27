#!/usr/bin/env bash
# swp.sh SUFFIX OUT ROUNDS "A=1 B=2" "A=2 B=2" ..: settings in turn in one process, two fixed texts; AS=5000: as two RTX 5000s. Names a setting leaves out are set to 0.
cd /nvme/strata-nemochonk; export WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9; [ "$AS" = 5000 ] && . scratch/as5000.sh
S=$1 O=$2 R=$3; shift 3; names=$(printf '%s\n' "$@" | tr ' ' '\n' | sed 's/=.*//' | grep . | sort -u)
L=; for c in "$@"; do f=; for n in $names; do v=$(printf '%s\n' $c | grep "^$n=" | sed 's/.*=//'); f="$f $n=${v:-0}"; done; L="$L,${f# }"; done
bash scratch/two_c.sh $S 5 --ctx ${CTX:-144384} --rounds $R --sweep "${L#,}" 2>&1 | grep '^round' > $O; python3 -I scratch/swp.py $O | sed -E 's/WM_//g; s/[A-Z_0-9]+=0 //g'
