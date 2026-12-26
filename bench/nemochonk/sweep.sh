#!/usr/bin/env bash
# sweep.sh OUT SCRIPT BIN ARG VAR VALUE..: the values there and back, one process each; SCRIPT is two.sh or yield.sh
cd /nvme/strata-nemochonk; O=runs/$1.log S=$2 B=$3 A=$4 V=$5; shift 5; F=("$@"); R=(); for v in "$@"; do R=("$v" "${R[@]}"); done
: > $O; for v in "${F[@]}" "${R[@]}"; do echo "== $V=$v" >> $O; env $V=$v timeout 150 bin/$S $B $A 2>&1 | grep '^round\|rror\|panic' | cut -c1-230 >> $O; done; echo END >> $O
