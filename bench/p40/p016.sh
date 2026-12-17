#!/usr/bin/env bash
# P016-P018 on the P40 (docs/p40/EXPERIMENTS.md). Prints a short summary at the end: paste that back.
#   bench/p40/p016.sh check <model dir>   logits with each new flag against the flags off, byte for byte (6 runs)
#   bench/p40/p016.sh speed <model dir>   prompt time, flags interleaved, 2 prompts x 4 arms x ROUNDS (default 3)
#   bench/p40/p016.sh ram   <model dir>   decode speed against page-locked RAM, --expert-fixed 0.80 / 0.88 / 0.93
# <model dir> holds trunk40-UD-Q6_K_XL.gguf and Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf.
# Needs the test pin (bench/p40/pin_check.sh --apply) and target/p40/release/strata-wm.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 2 ] || { sed -n 2,7p "$0"; exit 2; }
mode=$1 M=$2
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
VRAM=${VRAM:-17.5} RAM=${RAM:-10.8} ROUNDS=${ROUNDS:-3}
prof=bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt
P=bench/m5/prompts
run=bench/runs/p40-p016-$mode-$(date +%Y%m%d-%H%M)
mkdir -p "$run"
sum=$run/summary.txt
say() { echo "$*" | tee -a "$sum"; }
say "$mode  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')  vram $VRAM  ram $RAM"

off="WM_EXPERT_AHEAD=0 WM_PLE_AHEAD=0 WM_PS=0"
experts="WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=0 WM_PS=0"
plerows="WM_EXPERT_AHEAD=0 WM_PLE_AHEAD=1 WM_PS=0"
both="WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=0"
all="WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1"

# go <name> <env string> <strata-wm args...>; sets $rc and $txt
go() {
  local name=$1 env=$2; shift 2
  txt=$run/$name.txt rc=0
  # shellcheck disable=SC2086
  env $env WM_Q8_PLANES=1 WM_PF_TIME=1 bench/p40/run.sh "$run" "$name" "$@" >/dev/null || rc=$?
}
status() {
  case $rc in
    0) ;;
    3) echo "  [THROTTLED / off the pin]" ;;
    *) echo "  [FAILED rc=$rc: $(grep -v '^$' "$txt" 2>/dev/null | tail -3 | cut -c1-300)]" ;;
  esac
}
gen() { # <name> <env> <prompt> <new tokens> <ram GiB> <extra flags...>
  local name=$1 env=$2 prompt=$3 new=$4 ram=$5; shift 5
  go "$name" "$env" generate --tp --gpus '{gpu}' --tokens-file "$P/$prompt.ids" --max-new "$new" \
    --expert-vram "$VRAM" --expert-ram "$ram" --expert-profile "$prof" "$@" "$trunk" "$ple"
}

case $mode in
check)
  ref=
  check() { # <label> <env>
    local label=$1 name=${1// /-} md5
    go "$name" "$2" ref-forward '{out}' --tp --gpu '{gpu}' --no-taps --score-tail 256 --tokens-file "$P/ctx-1900.ids" \
      --expert-vram "$VRAM" --expert-ram "$RAM" --expert-profile "$prof" "$trunk" "$ple"
    local f=$run/raw/$name/logits.bin
    if [ -s "$f" ]; then md5=$(md5sum < "$f" | cut -c1-32); rm -f "$f"; else md5=none; fi
    local verdict
    if [ -z "$ref" ]; then ref=$md5; verdict=reference
    elif [ "$md5" = "$ref" ] && [ "$md5" != none ]; then verdict=same
    else verdict=DIFFERENT; fi
    say "$(printf '%-28s %s  %s%s' "$label" "$md5" "$verdict" "$(status)")"
  }
  check "off" "$off"
  check "expert ahead" "$experts"
  check "ple ahead" "$plerows"
  check "both + PS" "$all"
  ref=
  check "off, 512-row chunks" "$off WM_PREFILL_CHUNK=512"
  check "both, 512-row chunks" "$both WM_PREFILL_CHUNK=512"
  ;;
speed)
  arms=(off experts both all)
  for prompt in l4-json ctx-1900; do
    for r in $(seq "$ROUNDS"); do
      order=("${arms[@]}"); (( r % 2 )) || order=(all both experts off)
      for a in "${order[@]}"; do
        gen "$prompt-$a-$r" "${!a}" "$prompt" 32 "$RAM"
        line=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/^prompt ([0-9]+) tokens in ([0-9.]+) s \(([0-9.]+) t\/s.*median ([0-9.]+) ms.*/\1 tok  prompt \2 s  \3 t\/s  decode \4 ms/')
        ids=$(grep -E '^[0-9]+(,[0-9]+)*$' "$txt" | md5sum | cut -c1-8)
        say "$(printf '%-9s %-8s %s  %s  ids %s%s' "$prompt" "$a" "$r" "$line" "$ids" "$(status)")"
      done
    done
  done
  grep -h 'copied ahead' "$run"/*-both-1.txt 2>/dev/null | tail -1 | tee -a "$sum"
  ;;
ram)
  for r in 1 2; do
    cfgs=("0.80 10.8" "0.88 9.5" "0.93 8.6"); (( r % 2 )) || cfgs=("0.93 8.6" "0.88 9.5" "0.80 10.8")
    for c in "${cfgs[@]}"; do
      read -r share ram <<< "$c"
      gen "fixed-$share-$r" "$both" l4-json 256 "$ram" --expert-fixed "$share"
      t=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/.*median ([0-9.]+) ms.*p90 ([0-9.]+) ms.*/decode median \1 ms  p90 \2 ms/')
      e=$(grep -E '^experts: .*misses' "$txt" | sed -E 's/.*misses = ([0-9.]+) per token, ([0-9.]+) MiB per token; ([0-9]+) misses read.*/\1 misses\/tok  \2 MiB\/tok  \3 from file/')
      m=$(grep -oE 'MemAvailable:[0-9]+' "$run/fixed-$share-$r.ram.txt" 2>/dev/null | cut -d: -f2 | sort -n | head -1)
      f=$(grep -oE 'major faults [0-9]+' "$txt" | grep -oE '[0-9]+')
      say "$(printf 'fixed %s  ram %4s  run %s  %s  %s  min free RAM %s MiB  major faults %s%s' "$share" "$ram" "$r" "$t" "$e" "${m:-?}" "${f:-?}" "$(status)")"
    done
  done
  ;;
*) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
echo
echo "----- paste from here -----"
cat "$sum"
