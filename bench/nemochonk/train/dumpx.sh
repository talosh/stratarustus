#!/usr/bin/env bash
# the three sets with the inputs of blocks 12, 20, 28 and 36 as well
cd /nvme/strata-nemochonk/train; export WM_NEMO_TAPS=12,20,28,36; for s in xheld xgen x1; do ./dump.sh $PWD/$s.seqs $PWD/$s | tail -3; done; echo ALL
