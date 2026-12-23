#!/bin/bash
# The unified engine and the Rust server on the P5000 machine, step by step (docs/prompts/p5000-unified.md):
#   unified.sh build | engine | install | verify | rollback | report
# Every step ends with a line "NEXT: ...". `engine` needs both cards free; `install` and `rollback` change files only, never the service.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}; CFG=${CONFIG:-$P/serve/strata-rc2-144k.json}; URL=${URL:-http://127.0.0.1:8080}
OUT=$R/bench/runs/unified-p5k; mkdir -p "$OUT/raw"
API=$R/crates/strata-api/target/release/strata-api; ENG=$R/target/release/strata-wm
export RUSTFLAGS="-C target-cpu=westmere" WM_CUDA_ARCH=${WM_CUDA_ARCH:-sm_61,sm_75}
say() { echo "$*" | tee -a "$OUT/results.txt"; }
stop() { say "FAILED: $*"; echo "NEXT: STOP"; exit 1; }
avx() { objdump -d "$1" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm'; }

case "${1:-}" in
build)
    say "== build $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD)"
    [ -f "$CFG" ] || stop "no run config $CFG"
    cargo build --release -p strata-wm > "$OUT/raw/build-engine.txt" 2>&1 || stop "engine build, see $OUT/raw/build-engine.txt"
    (cd crates/strata-api && cargo build --release && cargo test --release) > "$OUT/raw/build-server.txt" 2>&1 || stop "server build or tests, see $OUT/raw/build-server.txt"
    say "server tests: $(grep -m1 'test result' "$OUT/raw/build-server.txt")"
    [ "$(avx "$ENG")$(avx "$API")" = 00 ] || stop "AVX instructions in a binary"
    line=$(cd "$P/terminal" && "$API" --check-config "$CFG" 2>&1) || stop "the Rust server refuses the production config: $line"
    grep -q 'ignored$' <<< "$line" && say "config notes: $(grep 'ignored$' <<< "$line")"
    say "config accepted; no AVX; engine $(sha256sum "$ENG" | cut -c1-16) server $(sha256sum "$API" | cut -c1-16)"
    echo "NEXT: step 3 (ask the owner), then: $0 engine" ;;
engine)
    say "== engine $(date -u +%FT%TZ)"
    [ -x "$ENG" ] || stop "run build first"
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "$used" -lt 500 ] || stop "a card is in use ($used MiB)"
    # the production engine and its own settings (config "env") against the new engine, same requests, same settings
    # WM_SHORT_ROWS / WM_TAIL_WIN 0: the new engine feeds up to 40 new tokens through decode's windows (T028: first token of a short turn 210 -> 53-81 ms, as
    # accurate against the reference, other rounding); off here, so that every token must be equal. WM_SPEC_SAMPLE=0: from temperature 0.95 on the new engine
    # draws its drafts (T036: same distribution, faster, other text for the same seed). The old engine does not know the three names.
    python3 - "$CFG" "$P/bin/strata-wm" "$ENG" "$OUT/raw/ids" <<'PY' 2>&1 | tee "$OUT/raw/ids.txt"
import json, os, subprocess, sys
cfg, old, new, out = sys.argv[1:]
c = json.load(open(cfg)); env = {**os.environ, **{k: str(v) for k, v in c.get("env", {}).items()}, "WM_SHORT_ROWS": "0", "WM_TAIL_WIN": "0", "WM_SPEC_SAMPLE": "0"}
ggufs = [a if os.path.isabs(a) else os.path.join(c.get("cwd", "."), a) for a in c["args"] if a.endswith(".gguf")][-2:]
sys.exit(subprocess.call([sys.executable, "bench/serve/ids_ab.py", old, new, *ggufs, out], env=env))
PY
    [ "${PIPESTATUS[0]}" = 0 ] || { say "$(grep -c DIFF "$OUT/raw/ids.txt") requests differ"; stop "the new engine does not give the same tokens, see $OUT/raw/ids.txt"; }
    say "engine: same tokens on $(grep -c same "$OUT/raw/ids.txt") requests"
    echo "NEXT: $0 install" ;;
install)
    say "== install $(date -u +%FT%TZ)"
    grep -q '^engine: same tokens' "$OUT/results.txt" 2>/dev/null || stop "run engine first"
    CONFIG=$CFG STRATA_PROD=$P STRATA_API_BUILD=$API ENGINE=$ENG tools/seamless/deploy_sc144.sh install > "$OUT/raw/install.txt" 2>&1 || { tail -5 "$OUT/raw/install.txt"; stop "install; run: $0 rollback"; }
    say "installed; $(STRATA_PROD=$P tools/serve/cutover.sh status | tail -1)"
    echo "NEXT: sudo llama-ctl use rc2-144k   and then: $0 verify" ;;
verify)
    say "== verify $(date -u +%FT%TZ)"
    L=$(ls "$P/run-rc2.sh" "$P/bin/run.sh" 2>/dev/null | head -1)
    key=""; k=$(grep -m1 '^key=' "$L") && eval "$k"       # the key as the launcher reads it; never printed
    KEY=$key python3 bench/p5k/unified_verify.py "$URL" 2>&1 | tee -a "$OUT/results.txt"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "NEXT: $0 rollback   and then: sudo llama-ctl use rc2-144k"; exit 1; }
    echo "NEXT: $0 report" ;;
rollback)
    say "== rollback $(date -u +%FT%TZ)"
    STRATA_PROD=$P tools/seamless/deploy_sc144.sh rollback || stop "rollback"
    say "the files are as they were before"
    echo "NEXT: sudo llama-ctl use rc2-144k   and then: $0 report" ;;
report)
    echo "---- copy from here"; cat "$OUT/results.txt"; echo "---- to here"
    echo "NEXT: commit and push" ;;
*) sed -n '2,4s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
