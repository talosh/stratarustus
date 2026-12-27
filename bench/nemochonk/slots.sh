#!/usr/bin/env bash
# replies by the number of expert slots, as two RTX 5000s, a load each, there and back: slots.sh SUFFIX "7503 7850 .."
cd /nvme/strata-nemochonk; . scratch/as5000.sh
for s in $2; do export WM_NEMO_SLOTS=$s; echo "slots $s: $(STEPS=64:192,64:192,64:192,64:192 FROM=8192 LIMIT=100 bin/session.sh $1 X=1 ${ROUNDS:-2} | cut -c40-170)"; done
echo END
