#!/bin/bash
# rp.sh NAME ENGINE DEPTH DELAY SECONDS [ENV=V..]: timeline of replies only, behind DEPTH tokens; NAME.sqlite. REPS replies of 300 tokens
cd /mnt/StorageMedia/dev/stratarustus-seamless/bench/runs/ur5k48/raw; N=$1; E=$2; D=$3; W=$4; S=$5; shift 5; NS=$(which nsys)
printf '#!/bin/bash\nexec %s profile -t cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --delay=%s --duration=%s --kill=none -o %s/%s.nsys -f true %s "$@"\n' "$NS" "$W" "$S" "$PWD" "$N" "$E" > wrap_$N.sh; chmod +x wrap_$N.sh
REPS=${REPS:-12} timeout 580 python3 depth.py $PWD/wrap_$N.sh D "$D" "$N" "$@" 2>&1 | cut -c1-200
$NS export --type sqlite -o $N.sqlite --force-overwrite true $N.nsys* > /dev/null 2>&1; rm -f $N.nsys* wrap_$N.sh; ls -la $N.sqlite | cut -c20-100
