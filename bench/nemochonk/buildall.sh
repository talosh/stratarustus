#!/usr/bin/env bash
# buildall.sh NAME: nemo_run.NAME (with force_patch.py), then the server for both card generations and the unit tests; a summary
N=/nvme/strata-nemochonk; cd /nvme/stratarustus-nemo
$N/bin/build75.sh $1 $N/scratch/force_patch.py
export CARGO_TARGET_DIR=$N/target
cargo build --release --offline -p strata-wm > $N/logs/build-both.log 2>&1; echo "server: exit $?"; grep -E '^(error|warning)' -A6 $N/logs/build-both.log | cut -c1-200 | head -30
cargo build --release --offline -p wm-engine --example nemo_run --example nemo_kl >> $N/logs/build-both.log 2>&1; echo "examples: exit $?"
for p in "wm-engine --lib" chonk-cpu strata-wm; do cargo test --release --offline -p $p > "$N/logs/unit-${p%% *}.log" 2>&1; echo "unit $p: exit $?; $(grep -E 'test result|FAILED|panicked' "$N/logs/unit-${p%% *}.log" | cut -c1-120 | sort | uniq -c | head -5 | tr '\n' ';')"; done
echo END
