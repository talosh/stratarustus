#!/usr/bin/env bash
# replies while N other threads compute: busy.sh SUFFIX "0 12 24" [ROUNDS]
cd /nvme/strata-nemochonk; export WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9
for n in $2; do
  U=$(mktemp); F=$(mktemp)
  bash scratch/two_c.sh $1 5 --ctx 144384 --rounds ${3:-2} > $F 2>&1 & p=$!
  # the hogs come once the engine has loaded
  while ! pgrep -f "nemo_run.$1 " >/dev/null; do sleep 0.2; done; sleep ${LOAD:-14}
  [ $n -gt 0 ] && { build-mem/hog $n 300 & h=$!; }
  wait $p; [ $n -gt 0 ] && kill $h 2>/dev/null
  echo "$n others:"; grep '^round' $F | cut -c1-260; rm -f $U $F
done
