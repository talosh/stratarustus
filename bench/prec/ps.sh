#!/bin/bash
# Prompt-speed switches on the P5000 (EXPERIMENTS.md PS-1, PS-2, PS-4, PS-5) and the loop check (PP-20).
# How to use it: docs/prompts/p5000-speed.md
#
#   bench/prec/ps.sh build             compile everything (no GPU; production may stay on)
#   bench/prec/ps.sh kernels           the new kernels alone: same output bit for bit? faster?   1.2 GB free on one card
#   bench/prec/ps.sh loops             does our arithmetic change the odds of a thinking loop?    both cards free
#   bench/prec/ps.sh engine [mode...]  the switches `kernels` picked, in the whole engine        both cards free
#   bench/prec/ps.sh report            results into EXPERIMENTS.md, and the report for the owner (no GPU)
#
# Each ends with one line "NEXT: ..." that says what to do. Nothing here stops a program, changes a setting, or writes
# outside this checkout and the folder for logit dumps ($KL). Results: bench/runs/ps/ (*.log and raw/ stay out of Git).
# engine modes: split (WM_ACT=x2f WM_ACT_PREFILL=x2), int8, x2f. Default: split int8.
# Env, normally not needed: GPU (card for `kernels`), PICK ("WM_..=.. ..." to test instead of the picked switches), CUDA_HOME,
#   ENVF (host file that sets MD, GPU_LOCK, TK), CTX (token fixtures), KL (logit dumps, outside Git), BIN, PY
set -uo pipefail
cd "$(dirname "$0")/../.."
for v in $(compgen -v WM_); do unset "$v"; done   # a switch left in the shell would spoil the "off" runs
unset CUDA_VISIBLE_DEVICES RUST_TEST_THREADS CARGO_TARGET_DIR
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9} CUDA_DEVICE_ORDER=PCI_BUS_ID WM_CUDA_ARCH=sm_61
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
R=bench/runs/ps; BIN=${BIN:-target/release/strata-wm}; BENCH=target/ps/ps_bench
L0=(--offline --release -p wm-cuda --test ps_int8 --test ps_split --test ps_x2 --test ps_x2f)
said=0
next() { echo; echo "NEXT: $*"; said=1; }
stop() { next "STOP. $*"; exit 1; }
state() { date -u '+%F %T UTC'; echo "commit: $(git rev-parse HEAD)$(git diff --quiet HEAD -- crates bench/kern bench/prec || echo ' + uncommitted changes')"
  echo "engine: $(sha256sum "$BIN")"; nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,power.limit,temperature.gpu,memory.free --format=csv; }

build() {
  echo "== 1/4 engine (the slowest part; no output while it compiles)"
  nice cargo build -q --offline --release || stop "The engine does not compile. Nothing was changed on the machine."
  echo "== 2/4 tests";  nice cargo test -q --no-run "${L0[@]}" || stop "The tests do not compile."
  echo "== 3/4 kernel bench"
  nice "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -Wno-deprecated-gpu-targets -Xcompiler -mno-avx -o $BENCH bench/kern/ps_bench.cu || stop "The kernel bench does not compile."
  echo "== 4/4 no instructions this CPU lacks"; bash tools/check_isa.sh || stop "The engine contains AVX instructions: it cannot run here."
  next "step 3 (ask the owner to free the cards)."
}

kernels() {
  [ -x $BENCH ] && [ -x "$BIN" ] || stop "Not built yet: do step 2 first."
  local K=$R/kernels g free s i
  read -r g free < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d , | sort -k2,2nr | head -1)
  [ -n "${GPU:-}" ] && g=$GPU free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "${free:-0}" -ge 1200 ] || stop "The cards are in use: ${free:-0} MiB free, 1200 needed. Do step 3 first (the owner decides)."
  rm -rf $K; mkdir -p $K; state > $K/config.txt
  echo "== 1/2 card $g: do the new kernels give the same output, bit for bit?"
  if ! WM_GPU_TESTS=1 WM_GPU=$g nice cargo test --no-fail-fast "${L0[@]}" -- --nocapture > $K/l0.txt 2>&1 \
     || [ "$(grep -c '^test result: ok. 1 passed' $K/l0.txt)" != 4 ] || [ "$(grep -c 'comparisons bitwise' $K/l0.txt)" != 8 ]; then
    grep -E 'panicked|differ|rror' $K/l0.txt | head -5; stop "The bit-for-bit test did not pass (details: $K/l0.txt)."; fi
  echo "   yes: 4 of 4 tests passed"
  echo "== 2/2 card $g: are they faster? (about 3 minutes)"
  CUDA_VISIBLE_DEVICES=$g $BENCH --t 1024,512 --rounds 15 --ms 20 --csv $K/kern.csv --pick $K/pick > $K/verdict.txt 2>&1 || { tail -3 $K/verdict.txt; stop "The kernel bench failed (details: $K/verdict.txt)."; }
  echo "after the bench: $(nvidia-smi -i "$g" --query-gpu=clocks.sm,clocks.mem,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null)" >> $K/config.txt
  sed -n '/VERDICT/,$p' $K/verdict.txt | grep -v hint:
  next "step 5 (loop check)."
}

setup() {  # the host file, upstream's Python, the weights, both cards free, the GPU lock
  ENVF=${ENVF:-/mnt/StorageMedia/agent/stratarustus-bench.env}; [ -f "$ENVF" ] && source "$ENVF"
  [ -n "${MD:-}" ] && [ -n "${GPU_LOCK:-}" ] && [ -n "${TK:-}" ] || stop "MD, GPU_LOCK or TK is not set (they come from $ENVF)."
  W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
  export MD GPU_LOCK TK BIN
  if [ ! -x upstream/.venv/bin/python ]; then   # upstream/ is not in Git: use the main checkout's (Python, tokenizer)
    m=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
    [ -x "$m/upstream/.venv/bin/python" ] || stop "No upstream/.venv/bin/python here or in $m."
    [ -e upstream ] || ln -s "$m/upstream" upstream
  fi
  upstream/.venv/bin/python -c 'import sys; sys.path.insert(0, "bench/oracle"); import tok_ids, kl' || stop "The Python helpers do not load (upstream/ incomplete?)."
  for f in $W; do [ -f "$f" ] || stop "Missing file: $f"; done
  for g in 0 1; do f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "${f:-0}" -ge 15000 ] || stop "Card $g has only ${f:-0} MiB free: production or a training job is running. Do step 3 first (the owner decides)."; done
  flock -n "$GPU_LOCK" true || stop "Another run holds the GPU lock ($GPU_LOCK)."
}

loops() {
  [ -x "$BIN" ] || stop "Not built yet: do step 2 first."
  local L=$R/loops D f
  setup
  D=${KL:-/mnt/StorageMedia/agent/pp-kl}/loop
  mkdir -p "$D"; f=$(df -BG --output=avail "$D" | tail -1 | tr -dc 0-9)
  [ "${f:-0}" -ge 10 ] || stop "Only ${f:-0} GB free where the logit dumps go ($D); 10 GB needed. Tell the owner."
  rm -rf $L "$D"/*; mkdir -p $L
  echo "== loop check: 5 prompts x 3 settings (about 25 minutes, up to 45)"
  echo "   (the owner's thinking loop, replayed: does int8 or split change the model's chance of ending its thinking?)"
  bench/loop/run.sh "$D" $L > $L/run.log 2>&1
  grep -sE 'FAILED' $L/runs.txt | head -5
  grep -sE '^>>>' $L/verdict.txt || { echo "   no verdict. The last lines of $L/run.log:"; tail -5 $L/run.log | sed 's/^/   /'; }
  echo "   logit dumps: $(du -sh "$D" | cut -f1) in $D (not needed after step 8)"
  if [ -n "$(cat $R/kernels/pick-x2.env $R/kernels/pick-i8.env 2>/dev/null)" ]; then next "step 6 (engine test)."
  else next "skip step 6 (no switch was faster in step 4). Go to step 7."; fi
}

gates() {  # <mode> <folder> <off env> <on env>: the output must not change by one bit
  local m=$1 M=$2 f
  echo "== $m, gate 1 of 2: decoding in windows = one token at a time"
  env WM_Q8_PLANES=1 WM_GRAPH=1 $4 nice flock "$GPU_LOCK" "$BIN" window-test $W > $M/window-test.txt 2>&1
  echo "== $m, gate 2 of 2: output of the last 256 tokens of a 2K and an 8K prompt, switches off / on, byte for byte"
  for f in src-2k src-8k; do rm -rf "$KL/$f/${m}_off" "$KL/$f/${m}_on"; done
  export "CFG_${m}_off=$3" "CFG_${m}_on=$4"
  CONFIGS="${m}_off ${m}_on" bench/qual/kl_ctx.sh "$KL" $M/kl-raw.txt 256 $C/src-2k.tokens $C/src-8k.tokens > $M/gate2.log 2>&1
  for f in src-2k src-8k; do
    if [ -s "$KL/$f/${m}_off/logits.bin" ] && cmp -s "$KL/$f/${m}_off/logits.bin" "$KL/$f/${m}_on/logits.bin"; then echo "$f identical"; rm -rf "$KL/$f/${m}_off" "$KL/$f/${m}_on"
    else echo "$f DIFFERENT or missing"; echo "   $f differs; kept for a closer look: $KL/$f/${m}_*" >&2; fi
  done > $M/logits.txt
  ! grep -q DIFFERENT $M/logits.txt && [ "$(grep -oE '\b60/60\b' $M/window-test.txt | wc -l)" = 2 ]
}

sweep() {  # <run folder> <env...>: the 8K prompt with room to spare, the 32K prompt at the 96K production context
  local d=$1; shift
  CAP_src_32k=$cap32 bench/ctx/sweep.sh $d 64 mtp $C/src-8k.tokens $C/src-32k.tokens -- "$@" WM_KV_STORAGE=resident WM_PF_TIME=1 >> $E/sweep.log 2>&1
}

speed() {  # <mode> <folder> <rounds> <off env> <on env>: off on on off
  local a x k
  for k in $(seq "$3"); do for a in off on on off; do
    printf '   %s %s\n' "$1" $a
    if [ $a = on ]; then sweep $2/on $5; else sweep $2/off $4; fi
    run=$((run + 1)); for x in $2/$a/raw/*-r1.*; do mv "$x" "${x/-r1./-run$run.}"; done   # the next call reuses the names
  done; done
}

engine() {
  [ -x "$BIN" ] || stop "Not built yet: do step 2 first."
  local m M act pf pick g f modes=${*:-split int8}; run=0 cap32=98304
  setup
  C=${CTX:-/mnt/StorageMedia/agent/stratarustus-ctx}; KL=${KL:-/mnt/StorageMedia/agent/pp-kl}/ps; E=$R/engine
  for f in $C/src-2k.tokens $C/src-8k.tokens $C/src-32k.tokens; do [ -f "$f" ] || stop "Missing file: $f"; done
  for m in $modes; do case $m in split|int8|x2f) ;; *) stop "Unknown mode: $m";; esac; done
  mkdir -p $E "$KL"; state > $E/config.txt; : > $E/sweep.log

  echo "== warm-up (not counted; about 3 minutes)"
  rm -rf $E/warmup; sweep $E/warmup WM_ACT=x2f WM_ACT_PREFILL=x2
  ran() { awk -F'\t' -v c="$1" '$1 ~ "^" c && $8 > 0 { ok = 1 } END { exit !ok }' $E/warmup/rows.tsv; }
  ran src-8k || { tail -3 $E/warmup/raw/src-8k*.log; stop "The engine does not run, even without the new switches (details: $E/warmup/raw/)."; }
  ran src-32k || { echo "   the 96K production context does not fit in this test: using a smaller one"; cap32=; }

  for m in $modes; do
    case $m in split) act="WM_ACT=x2f WM_ACT_PREFILL=x2" pf=x2;; x2f) act=WM_ACT=x2f pf=x2f;; int8) act=WM_BINARY_TAG=int8 pf=i8;; esac
    pick=${PICK:-$(cat $R/kernels/pick-$pf.env 2>/dev/null)}
    M=$E/$m; rm -rf $M; mkdir -p $M; echo "$pick" > $M/switches.txt
    [ -n "$pick" ] || { echo "== $m: skipped, the kernel test found no faster switch"; continue; }
    echo "== $m: testing [$pick]"
    gates $m $M "$act" "$act $pick" || { echo "   a gate failed: no speed runs"; continue; }
    echo "== $m, speed (about 9 minutes)"; speed $m $M 1 "$act" "$act $pick"
    python3 bench/prec/ps_verdict.py $E $m > $M/first.log
    if grep -q UNCLEAR $M/first.log; then echo "== $m: not clear yet, 2 more rounds (about 18 minutes)"; speed $m $M 2 "$act" "$act $pick"; fi
  done
  echo; python3 bench/prec/ps_verdict.py $E | tee $E/verdict.txt
  if grep -q '^>>> .*STOP' $E/verdict.txt; then stop "The output changed or a run failed. Do not repeat it: do step 7, then step 8."; fi
  next "step 7 (switch production back on)."
}

report() { python3 bench/prec/ps_report.py $R || stop "The report could not be written."; }

main() {
  trap 'c=$?; [ $said = 1 ] || { echo; echo "NEXT: STOP. The script ended early (exit $c). Tell the owner what the last lines say."; }' EXIT
  "$@"
  said=1
}
case ${1:-} in build|kernels|loops|engine|report) ;; *) sed -n '2,13p' "$0"; exit 2;; esac
mkdir -p $R target/ps
p=$(cat target/ps/pid 2>/dev/null)
if [ -n "$p" ] && [ "$p" != $$ ] && [[ $(tr '\0' ' ' < /proc/$p/cmdline) == *ps.sh* ]]; then
  echo "NEXT: WAIT. ps.sh is already running (process $p). Do not start it a second time."; exit 1; fi 2>/dev/null
echo $$ > target/ps/pid
main "$@" 2>&1 | tee "$R/$1.log"
exit "${PIPESTATUS[0]}"
