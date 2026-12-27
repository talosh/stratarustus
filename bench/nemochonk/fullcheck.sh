#!/usr/bin/env bash
# fullcheck.sh SUFFIX: every check of a build, one after the other on cards 1 and 2 (bin/nemo_run.SUFFIX, bin/strata-wm.SUFFIX): reference, chunks, repeats, server, Qwen4, background compaction, a sampled request
N=/nvme/strata-nemochonk; X=$1; cd $N; L=logs/fullcheck.$X.log; export SERVE_BIN=$N/bin/strata-wm.$X
{ date +%T; cp bin/nemo_run.$X bin/nemo_run.copy
  bin/checks.sh $X agree; cat logs/checks.$X.log
  echo "== the same windows over and over"; bin/same.sh $X 4
  bin/validate.sh; for f in check serve qwen; do echo "== $f"; grep -E 'geometric|of 30|all good|BAD|SAME|DIFF|exit' logs/validate.$f | cut -c1-300; done
  echo "== background"; python3 /nvme/stratarustus-nemo/bench/nemochonk/bg_check.py > logs/bg_check.out 2>&1; echo "exit $?" >> logs/bg_check.out; grep -E 'BAD|all good|exit|windows' logs/bg_check.out | cut -c1-200
  date +%T; echo END; } > $L 2>&1
