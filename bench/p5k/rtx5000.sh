#!/bin/bash
# The two P5000s of this machine replaced by two Quadro RTX 5000 (Turing, 16 GB): checks and installation, one step at a time.
#   bench/p5k/rtx5000.sh cards | same | full | install | rollback          guide: docs/prompts/rtx5000-swap.md
# Production must be off (sudo llama-ctl use off) for `same` and `full`. No step starts or stops the service.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); cd "$R"
P=${STRATA_PROD:-/home/agent/stratarustus-q6-rc2}; CFG=$P/serve/strata-rc2-144k.json
ENG=${ENGINE:-$R/target/rtx/release/strata-wm}; API=$R/crates/strata-api/target/release/strata-api
OUT=$R/bench/runs/rtx5000; RAW=$OUT/raw; mkdir -p "$RAW"
export FX=${FX:-$R/bench/runs/unified-p5k/raw/fx} CTX=${FX:-$R/bench/runs/unified-p5k/raw/fx} MD=${MD:-/home/agent/Strata-data-qwen4/models/qwen4-35b-a3b} CUDA_DEVICE_ORDER=PCI_BUS_ID
say() { echo "$*" | tee -a "$OUT/results.txt"; }
stop() { say "FAILED: $*"; echo "NEXT: STOP"; exit 1; }
archs() { /usr/local/cuda-12.9/bin/cuobjdump --list-elf "$1" 2>/dev/null | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' '; }
engine_ok() { [ -x "$ENG" ] || stop "no engine $ENG; build: see the guide"; case "$(archs "$ENG")" in *sm_75*) ;; *) stop "$ENG has no code for Turing ($(archs "$ENG")): on these cards it would compute garbage" ;; esac; }
free_cards() { local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$u" -lt 500 ] || stop "a card is in use ($u MiB); production off? (sudo llama-ctl use off)"; }
turing() { [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX 5000')" = 2 ] || stop "not two RTX 5000: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, )"; }
watch_mem() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 1 > "$RAW/$1.vram" & W=$!; trap 'kill $W 2>/dev/null' EXIT; }
peak() { kill $W 2>/dev/null; awk -F, '{if($2+0>m[$1])m[$1]=$2+0}END{for(i in m)printf "card %s %s MiB  ",i,m[i]}' "$RAW/$1.vram"; }

case "${1:-}" in
cards)
    say "== cards $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=index,name,memory.total,ecc.mode.current,pcie.link.gen.max,pcie.link.width.max,power.limit,driver_version --format=csv,noheader | tee -a "$OUT/results.txt"
    nvidia-smi nvlink --status 2>/dev/null | head -6
    turing
    nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | grep -qi enabled && stop "ECC is on: it takes part of the 16 GB. Ask the owner to switch it off (nvidia-smi -e 0, then a reboot)"
    [ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)" -ge 15900 ] || stop "less than 15,900 MiB on a card"
    engine_ok
    say "cards: two RTX 5000; engine $(sha256sum "$ENG" | cut -c1-16) for $(archs "$ENG")"
    echo "NEXT: $0 same" ;;
same)
    say "== same $(date -u +%FT%TZ)"; turing; engine_ok; free_cards; watch_mem same
    # p: the P5000 path on the new cards, against the P5000s' own replies; t: the Turing path as it is on the RTX 6000 machine (exact)
    rm -rf "$RAW/same"
    python3 bench/serve/engine_ab.py --arm "p=$ENG:WM_CC=61,WM_SHORT_ROWS=0,WM_TAIL_WIN=0,WM_KV_STORAGE=auto,WM_MTP_DEPTH=3,WM_BG_MTP=1" --arm "t=$ENG:WM_KV_STORAGE=auto" --order pt --reps 1 --out "$RAW/same" > "$RAW/same.txt" 2>&1 \
        || { tail -5 "$RAW/same.txt"; stop "the engine did not finish (memory? see $RAW/same)"; }
    grep -E '^(kind|prefill|greedy|sampled) ' "$RAW/same.txt" | tee -a "$OUT/results.txt"       # column p: P5000 path, t: Turing path
    python3 bench/p5k/rtx5000_compare.py "$RAW/same/runs.json" | tee -a "$OUT/results.txt"; ok=${PIPESTATUS[0]}
    say "peak: $(peak same)"
    [ "$ok" = 0 ] || stop "replies differ from the saved ones"
    echo "NEXT: $0 full" ;;
full)
    say "== full $(date -u +%FT%TZ)"; turing; engine_ok; free_cards; watch_mem full
    export WM_Q8_PLANES=1 WM_GRAPH=1 WM_KV_STORAGE=auto WM_MTP_DEPTH=${DEPTH:-3} WM_BG_MTP=1 WM_BG_MIN_FREE_MB=492 WM_BG_SPEC=1 WM_SHORT_ROWS=0 WM_TAIL_WIN=0 WM_SPEC_LENIENT=0
    T=$MD/trunk40-UD-Q6_K_XL.gguf; L=$MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
    python3 bench/p5k/bgspec_mem_p5k.py "$ENG" "$RAW/mem.json" 1 > "$RAW/mem.txt" 2>&1; a=$?; tail -1 "$RAW/mem.txt" | sed 's/^/a memory written beside 84K tokens: /' | tee -a "$OUT/results.txt"
    python3 bench/p5k/extend_p5k.py "$ENG" "$RAW/extend.json" > "$RAW/extend.txt" 2>&1; b=$?; tail -1 "$RAW/extend.txt" | sed 's/^/a memory continued at its limit: /' | tee -a "$OUT/results.txt"
    python3 bench/serve/midreply_demote_test.py "$ENG" "$T" "$L" "$RAW/demote.json" > "$RAW/demote.txt" 2>&1; c=$?; tail -1 "$RAW/demote.txt" | cut -c1-300 | tee -a "$OUT/results.txt"
    say "peak: $(peak full)"
    [ "$a$b$c" = 000 ] || stop "full card: exit codes $a $b $c, see $RAW"
    echo "NEXT: $0 install   (writes to production's folder: only with the owner's word)" ;;
install)
    say "== install $(date -u +%FT%TZ)"; engine_ok
    [ "$(objdump -d "$ENG" | grep -cE '\sv[a-z0-9]+\s+.*%[xyz]mm')" = 0 ] || stop "the engine has AVX instructions"
    python3 - "$CFG" "$RAW/config.json" <<'PY' || stop "config"
import json, re, sys
t = open(sys.argv[1]).read()
if "WM_SPEC_LENIENT" not in json.loads(t)["env"]:                     # newer cards default to 0.3, which is lossy; 0 = exact, as here today
    t, n = re.subn(r'("WM_MTP_DEPTH":\s*"\d+")', r'\1, "WM_SPEC_LENIENT": "0"', t)
    assert n == 1
t, n = re.subn(r'"WM_MTP_DEPTH":\s*"\d+"', '"WM_MTP_DEPTH": "3"', t)              # owner, 2026-12-23: 5 is not faster on these cards (UR5K-2)
assert n == 1 and json.loads(t)["env"]["WM_SPEC_LENIENT"] == "0" and json.loads(t)["env"]["WM_MTP_DEPTH"] == "3"
open(sys.argv[2], "w").write(t)
PY
    (cd "$P/terminal" && "$API" --check-config "$RAW/config.json" > /dev/null 2>&1) || stop "the server refuses the config"
    for f in bin/strata-wm serve/strata-rc2-144k.json VERSION; do [ -e "$P/$f.p5000" ] || cp -p "$P/$f" "$P/$f.p5000"; done
    install -m 755 "$ENG" "$P/bin/strata-wm.new" && mv "$P/bin/strata-wm.new" "$P/bin/strata-wm" && install -m 644 "$RAW/config.json" "$CFG" || stop "copy"
    echo "q6-rc2 + seamless-144k for two RTX 5000 (also runs on the P5000s): $(git rev-parse --short HEAD); engine sha256 $(sha256sum "$ENG" | cut -d' ' -f1), $(archs "$ENG"). The P5000 version: *.p5000 (bench/p5k/rtx5000.sh rollback)." > "$P/VERSION"
    say "installed: engine $(sha256sum "$P/bin/strata-wm" | cut -c1-16) for $(archs "$P/bin/strata-wm"), WM_SPEC_LENIENT=0 WM_MTP_DEPTH=3"
    echo "NEXT: sudo llama-ctl use rc2-144k   and then: bench/p5k/unified.sh verify" ;;
rollback)
    say "== rollback $(date -u +%FT%TZ)"
    for f in bin/strata-wm serve/strata-rc2-144k.json VERSION; do [ -e "$P/$f.p5000" ] && cp -p "$P/$f.p5000" "$P/$f"; done
    say "the P5000 version is back: only for the P5000 cards" ;;
*) sed -n '2,4s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
