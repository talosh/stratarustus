#!/bin/bash
# shortprof.sh BIN ROWS OUT ENV=..: nsys of turns with ROWS new tokens on a 20K conversation (last turn is what counts)
cd /nvme/strata-nemochonk/scratch; . ./q8env.sh; B=$1; R=$2; O=$3; shift 3; MD=/nvme/stratarustus-data/models
export NEW=$R; ARM="p=$B,WM_SHORT_ROWS=8$(for e in "$@"; do echo -n ",$e"; done)"
./gpu.sh /usr/local/cuda-12.9/bin/nsys profile -t cuda --cuda-graph-trace=node -s none -y 0 -f true -o $O python3 turnq.py q8L.ids $MD/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf $PLE 3 "$ARM" 2>&1 | grep -E '^p |new tokens|rror'
/usr/local/cuda-12.9/bin/nsys export --type sqlite --force-overwrite true -o $O.sqlite $O.nsys-rep > /dev/null 2>&1; ls -la $O.sqlite | cut -c24-
