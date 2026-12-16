#!/bin/bash
# Seamless compaction, lenient draft acceptance and the fused expert block on the P5000 (docs/P5000_TEST_PLAN.md).
# How to use it: docs/prompts/p5000-seamless.md
#
#   bench/p5k/sc.sh build    compile the engine, a reference engine (p5k-speed) and the tests; make the fixtures   no GPU
#   bench/p5k/sc.sh memprobe what a background session costs on these cards; prints the SC_ENV to use        both cards free
#   bench/p5k/sc.sh check    kernel tests, same output as the reference, background sessions, fault injection     both cards free
#   bench/p5k/sc.sh memory   background memory at 32K/64K/96K, slice settings against foreground speed            both cards free
#   bench/p5k/sc.sh speed    lenient acceptance: decode speed and answer quality                                 both cards free
#   bench/p5k/sc.sh e2e      compaction end to end (conversation, tool output, thinking)                         both cards free
#   bench/p5k/sc.sh report   bench/runs/sc/REPORT.md and the text for the owner                                  no GPU
#
# Each ends with one line "NEXT: ..." that says what to do. Nothing here stops a program, changes a setting, or writes
# outside this checkout, its reference worktree (../stratarustus-sc-base) and bench/runs/sc/.
# Env: SC_ENV ("WM_X=1 WM_Y=2", the engine settings memprobe prints; applied after the cleanup below), and normally not
#   needed: ENVF (host file that sets MD, GPU_LOCK, TK), CUDA_HOME, PY.
set -uo pipefail
cd "$(dirname "$0")/../.."
for v in $(compgen -v WM_); do unset "$v"; done   # a switch left in the shell would change what is measured
export WM_Q8_PLANES=1 WM_GRAPH=1                  # as production: verify windows and chunked prefill need the planar weights
for kv in ${SC_ENV:-}; do case $kv in WM_*=*) export "$kv" ;; *) echo "SC_ENV: ignored '$kv'" ;; esac; done
unset CUDA_VISIBLE_DEVICES RUST_TEST_THREADS CARGO_TARGET_DIR
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9} CUDA_DEVICE_ORDER=PCI_BUS_ID WM_CUDA_ARCH=sm_61
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
ROOT=$PWD; R=$ROOT/bench/runs/sc; BIN=$ROOT/target/release/strata-wm; BASE=$ROOT/target/sc-base/release/strata-wm
BASEDIR=$(dirname "$ROOT")/stratarustus-sc-base
export FX=$R/fx
said=0
next() { echo; echo "NEXT: $*"; said=1; }
stop() { next "STOP. $*"; exit 1; }
state() { date -u '+%F %T UTC'; echo "SC_ENV: ${SC_ENV:-(none)}"; echo "commit: $(git rev-parse HEAD)$(git diff --quiet HEAD -- crates bench tools || echo ' + uncommitted changes')"
  echo "engine: $(sha256sum "$BIN" | cut -c1-16)  reference: $(git -C "$BASEDIR" rev-parse --short HEAD 2>/dev/null)"
  nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,power.limit,temperature.gpu,memory.free,pcie.link.gen.current,pcie.link.width.current --format=csv; }

env_setup() {  # the host file, upstream's Python and server code, the weights
  ENVF=${ENVF:-/mnt/StorageMedia/agent/stratarustus-bench.env}; [ -f "$ENVF" ] && source "$ENVF"
  [ -n "${MD:-}" ] && [ -n "${GPU_LOCK:-}" ] && [ -n "${TK:-}" ] || stop "MD, GPU_LOCK or TK is not set (they come from $ENVF)."
  W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
  for f in $W; do [ -f "$f" ] || stop "Missing file: $f"; done
  [ -d "$MD/mtp-rt" ] || echo "   note: $MD/mtp-rt is missing: the engine runs without drafts, so the speed step measures nothing."
  if [ ! -x upstream/.venv/bin/python ]; then   # upstream/ is not in Git: use the main checkout's (Python, tokenizer, server code)
    m=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
    [ -x "$m/upstream/.venv/bin/python" ] || stop "No upstream/.venv/bin/python here or in $m."
    [ -e upstream ] || ln -s "$m/upstream" upstream
  fi
  PY=${PY:-$ROOT/upstream/.venv/bin/python}
  export MD GPU_LOCK TK STRATA_TOKENIZER=$TK STRATA_TERMINAL=$ROOT/upstream/strata/terminal
  [ -f "$STRATA_TERMINAL/serve/frontend.py" ] || stop "No upstream/strata/terminal/serve/frontend.py (the chat template code)."
  $PY -c 'import sys; sys.path.insert(0, "tools/seamless"); import seamless; seamless.load_text_side()' \
    || stop "The compaction controller cannot load the tokenizer and chat template (TK=$TK)."
}
cards_free() {
  local g f
  for g in 0 1; do f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "${f:-0}" -ge 15000 ] || stop "Card $g has only ${f:-0} MiB free: production or a training job is running. Do step 3 first (the owner decides)."; done
  flock -n "$GPU_LOCK" true || stop "Another run holds the GPU lock ($GPU_LOCK)."
}
built() { [ -x "$BIN" ] && [ -x "$BASE" ] && [ -s "$FX/mix-32k.tokens" ] && [ -s "$R/wl/chat.tokens" ] || stop "Not built yet: do step 2 first."; }
# bg_test with the verbose log (<out>.progress), the engine's trace (<out>.log) and the stall guard; on a failure the
# last lines of the live log and the stall diagnosis are printed. bgt <out.json> <seconds> [bg_test options]
bgt() {
  local o=$1 t=$2 rc s; shift 2
  echo "   (live log: $o.progress)"
  BG_VERBOSE=1 WM_BG_TRACE=1 flock "$GPU_LOCK" timeout "$t" python3 -u bench/serve/bg_test.py "$BIN" $W "$o" "$@" > "$o.out" 2> "$o.progress"
  rc=$?
  if [ $rc != 0 ] || grep -qE 'Traceback|STALL' "$o.out" "$o.progress"; then
    echo "   the test did not finish cleanly (exit $rc). Its last lines:"; tail -15 "$o.progress" | sed 's/^/   | /'
    for s in "$o"*.stall.txt; do [ -f "$s" ] && { echo "   stall diagnosis: $s"; head -14 "$s" | sed 's/^/   | /'; }; done
  fi
  return $rc
}
J() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))" "$@" 2>/dev/null || echo "?"; }

build() {
  env_setup
  echo "== 1/6 engine (the slowest part; no output while it compiles)"
  nice cargo build -q --offline --release || stop "The engine does not compile. Nothing was changed on the machine."
  echo "== 2/6 tests: CPU unit tests run now, GPU tests compile"
  nice cargo test -q --offline --release -p strata-wm > /tmp/sc-unit.$$ 2>&1 || { tail -15 /tmp/sc-unit.$$; stop "A CPU unit test fails."; }
  grep -E '^test result' /tmp/sc-unit.$$ | head -3; rm -f /tmp/sc-unit.$$
  nice cargo test -q --offline --release -p wm-cuda --test moe_q6k --no-run || stop "The GPU tests do not compile."
  echo "== 3/6 reference engine: the p5k-speed commit this branch starts from"
  local base; base=$(git merge-base HEAD origin/p5k-speed) || stop "No origin/p5k-speed: run git fetch origin."
  if [ -d "$BASEDIR" ]; then git -C "$BASEDIR" checkout -q --detach "$base" || stop "Cannot update $BASEDIR."
  else git worktree add -q --detach "$BASEDIR" "$base" || stop "Cannot create $BASEDIR."; fi
  (cd "$BASEDIR" && CARGO_TARGET_DIR=$ROOT/target/sc-base nice cargo build -q --offline --release -p strata-wm) || stop "The reference engine does not compile."
  echo "== 4/6 no instructions this CPU lacks"; bash tools/check_isa.sh || stop "The engine contains AVX instructions: it cannot run here."
  echo "== 5/6 fixtures (token files of this repository's own texts)"
  mkdir -p "$FX/src"
  [ -s "$FX/src/src-8k.tokens" ] || $PY bench/ctx/make_fixture.py "$TK" "$FX/src/src-8k.tokens" 8192 > /dev/null || stop "make_fixture.py failed."
  if [ ! -s "$FX/mix-32k.tokens" ]; then
    cat README.md ARCHITECTURE.md EXPERIMENTS.md docs/*.md > "$FX/mix.txt"
    $PY bench/oracle/tok_ids.py "$TK" "@$FX/mix.txt" > "$FX/mix.ids" || stop "tok_ids.py failed."
    python3 - "$FX" <<'E' || stop "The document fixture is too short."
import sys
d = sys.argv[1]; ids = open(f"{d}/mix.ids").read().strip().split(",")
assert len(ids) >= 32768, len(ids)
for n in (8192, 32768):
    open(f"{d}/mix-{n // 1024}k.tokens", "w").write(",".join(ids[:n]))
E
  fi
  echo "== 6/6 decode workloads"
  [ -s "$R/wl/chat.tokens" ] || $PY bench/mtp/workloads.py "$R/wl" > /dev/null || stop "workloads.py failed."
  ls "$R/wl" | tr '\n' ' '; echo
  next "step 3 (ask the owner to free the cards)."
}

memprobe() {
  built; env_setup; cards_free
  local P=$R/memprobe c o
  rm -rf $P; mkdir -p $P; state > $P/config.txt
  echo "== what one background session costs, and whether it works (2 runs, about 8 minutes)"
  for c in mtp nomtp; do
    o=$P/$c.json
    echo "-- $c (background drafter state $([ $c = mtp ] && echo on || echo off))"
    WM_MEM_LOG=1 WM_BG_MIN_FREE_MB=0 WM_BG_MTP=$([ $c = mtp ] && echo 1 || echo 0) bgt $o 900 --only memory,parity
  done
  python3 - "$P" <<'PY' | tee $P/verdict.txt
import json, re, sys
P = sys.argv[1]; best = None
for c in ("mtp", "nomtp"):
    try:
        d = json.load(open(f"{P}/{c}.json")); log = open(f"{P}/{c}.json.log").read()
    except OSError:
        print(f"{c}: no result"); continue
    m = re.search(r"session \d+ created: (\d+) / (\d+) MiB", log)
    cost = max(int(m.group(1)), int(m.group(2))) if m else None
    free = min(int(x) for x in d["memory"]["before"].split("free=")[1].split()[0].split(",")) if "memory" in d else None
    par = d.get("parity", {})
    ok = cost is not None and par.get("resume") == par.get("expect_resume") and not str(par.get("jack", "")).startswith("JERR")
    oom = "out of memory" in log.lower()
    print(f"{c}: free before {free} MiB, a session took {cost} MiB per card, adopted correctly: {ok}{', OUT OF MEMORY in the log' if oom else ''}")
    if ok and not oom and best is None and free is not None:
        best = (c, cost, free)
if best:
    c, cost, free = best
    need = min(cost + 192, free)
    print(f"USE: SC_ENV=\"WM_BG_MIN_FREE_MB={need} WM_BG_MTP={1 if c == 'mtp' else 0}\"")
else:
    print("USE: none (no setting fits a background session on these cards)")
PY
  if grep -q '^USE: SC_ENV=' $P/verdict.txt; then
    next "step 5, with the setting above: put $(sed -n 's/^USE: //p' $P/verdict.txt) in front of every sc.sh command from now on."
  else next "step 9 (switch production back on), then step 10 (report). The cards have no room for a background session."; fi
}

check() {
  built; env_setup; cards_free
  local C=$R/check ok=1 f
  rm -rf $C; mkdir -p $C; state > $C/config.txt
  echo "== 1/4 kernel tests, card 0 (the fused expert block must give the same bits as the three kernels)"
  WM_GPU_TESTS=1 WM_GPU=0 WM_GGUF="$MD/trunk40-UD-Q6_K_XL.gguf" nice flock "$GPU_LOCK" cargo test -q --offline --release -p wm-cuda --test moe_q6k \
    -- --nocapture --test-threads=1 > $C/l0.txt 2>&1
  if grep -q '^test result: ok. 4 passed' $C/l0.txt; then echo "   pass: 4 of 4"; grep -E 'grid 0' $C/l0.txt | sed 's/^/   /'
  else ok=0; grep -E 'panicked|FAILED' $C/l0.txt | head -5; echo "   FAIL (details: $C/l0.txt)"; fi
  echo "== 2/4 same output as the reference engine (greedy and sampled, 10 requests; about 6 minutes)"
  if flock "$GPU_LOCK" timeout 1800 python3 bench/serve/ids_ab.py "$BASE" "$BIN" $W $C/gate > $C/gate.out 2>&1; then echo "   pass: identical"
  else ok=0; grep -E 'DIFF|FAIL|Error|rror' $C/gate.out | head -6; echo "   FAIL (details: $C/gate.out)"; fi
  echo "== 3/4 background sessions (about 10 minutes)"
  bgt $C/bg.json 2400 || ok=0
  f=$C/bg.json
  echo "   adopted at the right place: $(J $f "d['parity']['resume']==d['parity']['expect_resume']")  background generation = foreground: $(J $f "d['bggen']['same_ids']") (first difference: $(J $f "d['bggen']['first_diff']"); paged background KV may drift after a few tokens)"
  echo "   foreground unchanged during a background read: $(J $f "d['isolate']['same_ids']")  speed kept: $(J $f "round(d['isolate']['ratio'],2)")  longest gap: $(J $f "d['isolate']['with_bg_gaps']['max_ms']") ms"
  echo "   catch-up reused: $(J $f "d['catchup']['reused']")  stop: $(J $f "d['stop']['fg_after_ok']")"
  echo "   background job errors: isolate $(J $f "d['isolate'].get('error')"), stop $(J $f "d['stop']['done'] if d['stop']['done'].startswith('JERR') else None")"
  for k in "d['parity']['resume']==d['parity']['expect_resume']" "d['bggen']['n']==64 and (d['bggen']['same_ids'] or d['bggen']['first_diff']>=8)" "d['isolate']['same_ids']" "d['catchup']['reused']>0" "d['stop']['fg_after_ok']"; do
    [ "$(J $f "$k")" = True ] || ok=0; done
  echo "== 4/4 fault injection (a background job fails; the foreground must not notice)"
  for x in create slice; do
    bgt $C/fault-$x.json 900 --fault $x
    f=$C/fault-$x.json.$x; r=$(J $f "d['fault_test']['job'].startswith('JERR') and d['fault_test']['same_ids']")
    echo "   $x: $r"; [ "$r" = True ] || ok=0
  done
  [ $ok = 1 ] && echo "CHECK: PASS" > $C/verdict.txt || echo "CHECK: FAIL" > $C/verdict.txt; cat $C/verdict.txt
  if [ $ok = 1 ]; then next "step 6 (memory)."; else next "step 9 (switch production back on), then step 10 (report). Do not run steps 6 to 8."; fi
}

memory() {
  built; env_setup; cards_free
  local M=$R/memory kv ctx w f
  rm -rf $M; mkdir -p $M; state > $M/config.txt
  echo "== 1/2 free memory per card with a background session (6 runs, about 10 minutes)"
  for kv in paged auto; do for ctx in 32768 65536 98304; do
    WM_BG_KV=$kv bgt $M/mem-$kv-$ctx.json 900 --ctx $ctx --only memory
    f=$M/mem-$kv-$ctx.json
    echo "   $kv ${ctx}: before $(J $f "d['memory']['before'].split('free=')[1].split()[0]") MiB, with a session $(J $f "d['memory']['with_session'].split('free=')[1].split()[0]") MiB"
  done; done
  echo "== 2/2 foreground speed while a 24K background read runs (5 runs, about 15 minutes)"
  for w in "paged 64" "paged 128" "paged 256" "auto-win 8" "auto-win 0"; do
    set -- $w; f=$M/iso-$1-$2.json
    if [ $1 = paged ]; then WM_BG_KV=paged WM_BG_CHUNK=$2 bgt $f 900 --only isolate
    else WM_BG_KV=auto WM_BG_WIN_ROWS=$2 bgt $f 900 --only isolate; fi
    echo "   $1 $2: ids unchanged $(J $f "d['isolate']['same_ids']"), speed kept $(J $f "round(d['isolate']['ratio'],2)"), gap p99 $(J $f "d['isolate']['with_bg_gaps']['p99_ms']") ms, max $(J $f "d['isolate']['with_bg_gaps']['max_ms']") ms, background rows $(J $f "d['isolate']['bg_rows_during_fg']")"
  done
  next "step 7 (speed)."
}

speed() {
  built; env_setup; cards_free
  local S=$R/speed
  rm -rf $S; mkdir -p $S; state > $S/config.txt
  echo "== 1/2 decode speed: exact and lenient acceptance, draft depth 3 (default), 4, 5 (about 20 minutes)"
  timeout 3600 python3 bench/mtp/sampled.py "$R/wl" $S/decode --exe "$BIN" --seeds 3 --new 256 \
    --cfg "exact:" --cfg "l1:lenient=1" --cfg "l05:lenient=0.5" --cfg "l03:lenient=0.3" \
    --cfg "d4:mtp_depth=4" --cfg "l03d4:lenient=0.3 mtp_depth=4" --cfg "l03d5:lenient=0.3 mtp_depth=5" > $S/decode.out 2>&1 \
    || { tail -5 $S/decode.out; stop "The speed run failed (details: $S/decode.out)."; }
  grep -A12 '^t/s' $S/decode.out
  echo "== 2/2 answer quality: exact against lenient 0.3 (about 40 minutes)"
  timeout 5400 $PY bench/mtp/lenient_quality.py $S/quality --exe "$BIN" --seeds 2 --cfg "exact:" --cfg "l03:lenient=0.3" > $S/quality.out 2>&1 \
    || { tail -5 $S/quality.out; stop "The quality run failed (details: $S/quality.out)."; }
  tail -12 $S/quality.out
  next "step 8 (compaction end to end)."
}

e2e() {
  built; env_setup; cards_free
  local E=$R/e2e
  rm -rf $E; mkdir -p $E; state > $E/config.txt
  echo "== 1/2 conversation and tool output: no compaction / compaction that stops / background compaction (about 30 minutes)"
  WM_BG_TRACE=1 timeout 5400 $PY bench/serve/seamless_e2e.py "$BIN" $W $E/a --profiles chat,tools --turns 40 --modes none,sync,async > $E/a.out 2>&1 \
    || { tail -5 $E/a.out; stop "The end-to-end run failed (details: $E/a.out)."; }
  echo "== 2/2 with thinking: old thinking dropped / kept (about 30 minutes)"
  WM_BG_TRACE=1 timeout 5400 $PY bench/serve/seamless_e2e.py "$BIN" $W $E/b --profiles think,think-all --turns 40 --modes none,async > $E/b.out 2>&1 \
    || { tail -5 $E/b.out; stop "The thinking run failed (details: $E/b.out)."; }
  summary_e2e
  next "step 9 (switch production back on)."
}

summary_e2e() {
  python3 - "$R/e2e" <<'E'
import json, sys, os
for part in ("a", "b"):
    p = os.path.join(sys.argv[1], part, "report.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    for k, v in d.items():
        if not isinstance(v, dict) or "work_wall_s" not in v:
            continue
        t, f = v.get("decode_tps", {}), v.get("ttft_s", {})
        g = lambda x: "-" if x is None else f"{x:.0f}"
        comp = v.get("compactions") or []
        gp = v.get("gaps_ms", {})
        print(f"{k:16s} wall {v['work_wall_s']:7.1f} s | decode {g(t.get('normal_p50'))} / during {g(t.get('busy_p50'))} / after {g(t.get('after_commit_p50'))} t/s"
              f" | longest gap {gp.get('all_max', '-')} ms | quiz {v.get('quiz_score', '-')}/{v.get('quiz_of', '-')}"
              f" | compactions {len(comp)} (stopped {sum(1 for c in comp if c.get('sync'))}) | peak {v.get('peak_view')}"
              f" | first token {f.get('normal_p50', '-')} s, at commits {f.get('commit_turns', '-')}")
E
}

report() {
  local O=$R/REPORT.md
  [ -d $R/check ] || [ -d $R/memprobe ] || stop "Nothing to report: no test step ran."
  {
    echo "# P5000: seamless branch results"; echo; echo '```'; cat $R/check/config.txt; echo '```'; echo
    if [ -f $R/memprobe/verdict.txt ]; then echo "## Background session memory"; echo '```'; cat $R/memprobe/verdict.txt
      grep -h -A40 'with background session' $R/memprobe/*.json.log 2>/dev/null | grep '^\[mem\]' | head -40; echo '```'; echo; fi
    echo "## Check"; echo '```'; cat $R/check/verdict.txt 2>/dev/null; grep -E 'grid 0' $R/check/l0.txt 2>/dev/null; tail -12 $R/check/gate.out 2>/dev/null
    for f in $R/check/bg.json; do [ -f $f ] && python3 -c "
import json; d=json.load(open('$f'))
for k in ('parity','bggen','isolate','catchup','stop'):
    v=d.get(k,{}); print(k, {a:b for a,b in v.items() if not isinstance(b,list)})"; done
    for x in create slice; do [ -f $R/check/fault-$x.json.$x ] && echo "fault $x: $(J $R/check/fault-$x.json.$x "d['fault_test']")"; done
    echo '```'
    if [ -d $R/memory ]; then echo; echo "## Memory and slices"; echo '```'
      for f in $R/memory/mem-*.json; do echo "$(basename $f .json): $(J $f "d['memory']")"; done
      for f in $R/memory/iso-*.json; do echo "$(basename $f .json): $(J $f "{k:v for k,v in d['isolate'].items() if k in ('same_ids','alone_tps','with_bg_tps','ratio','with_bg_gaps','bg_rows_during_fg')}")"; done
      echo '```'; fi
    if [ -d $R/speed ]; then echo; echo "## Lenient acceptance"; echo '```'; grep -A12 '^t/s' $R/speed/decode.out; echo; tail -12 $R/speed/quality.out; echo '```'; fi
    if [ -d $R/e2e ]; then echo; echo "## Compaction end to end"; echo '```'; summary_e2e; echo '```'; fi
  } > $O
  mkdir -p $R/results; for d in memprobe check memory speed e2e; do [ -d $R/$d ] || continue
    find $R/$d -maxdepth 3 \( -name '*.json' -o -name '*.out' -o -name '*.txt' -o -name '*.progress' -o -name '*.json.create' -o -name '*.json.slice' \) -size -2M \
      -exec sh -c 'mkdir -p "$0/$(dirname "${1#$2/}")" && cp "$1" "$0/${1#$2/}"' "$R/results" {} "$R" \; ; done
  echo "----- copy from here -----"; cat $O; echo "----- to here -----"
  next "commit and push."
}

case "${1:-}" in
  build) build ;; memprobe) memprobe ;; check) check ;; memory) memory ;; speed) speed ;; e2e) e2e ;; report) report ;;
  *) echo "usage: $0 build|memprobe|check|memory|speed|e2e|report"; exit 2 ;;
esac
[ $said = 1 ] || next "STOP. The step ended without a verdict: tell the owner."
