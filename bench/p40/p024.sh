#!/usr/bin/env bash
# P024 on the P40: Q6 at 8K, 32K, 64K and 96K of context, one run each. Each prompt has a code planted 10% in and asks
# for it at the end. Stops at the first length that does not run.
#   bench/p40/p024.sh <model dir>                        (STEPS="65536 98304" bench/p40/p024.sh ... for some lengths only)
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,4p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
STEPS=${STEPS:-"8192 32768 65536 98304"}
# vram  fixed   ram   (P023's setting; then the same with 1 GiB more of the experts in RAM, tried if the first does not fit)
configs=("18.32 0.9645 7.3" "17.32 0.9625 8.3")
run=bench/runs/p40-p024-context-$(date +%Y%m%d-%H%M)
mkdir -p "$run/raw"
sum=$run/summary.txt
say() { echo "$*" | tee -a "$sum"; }
say "long context  Q6  commit $(git rev-parse --short HEAD)  $(date '+%F %H:%M')"

c=0
for cap in $STEPS; do
  k=$((cap / 1024))K
  ids=$run/raw/prompt-$k.ids
  python3 - "$cap" "$ids" <<'PY' || exit 1
import gzip, json, sys
d = json.load(gzip.open("bench/p40/needle-ids.json.gz"))
n = int(sys.argv[1]) - 256
body = n - 1 - len(d["needle"]) - len(d["question"])
at = body // 10
assert body <= len(d["hay"]), "haystack too short"
p = [d["bos"]] + d["hay"][:at] + d["needle"] + d["hay"][at:body] + d["question"]
open(sys.argv[2], "w").write(",".join(map(str, p)))
PY
  while :; do
    read -r vram fixed ram <<< "${configs[c]}"
    echo "--- $k, ${vram} GiB of experts in VRAM ... (model and PLE table load first, then the prompt)"
    name=ctx-$k-v$vram rc=0
    WM_MAX_CTX=$cap WM_KV_STORAGE=resident WM_MEM_LOG=1 WM_PLE_RESIDENT=1 \
      WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
      bench/p40/run.sh "$run" "$name" generate --tp --gpus '{gpu}' --tokens-file "$ids" --max-new 64 \
      --expert-vram "$vram" --expert-ram "$ram" --expert-fixed "$fixed" \
      --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt "$trunk" "$ple" >/dev/null || rc=$?
    txt=$run/$name.txt
    gen=$(grep -E '^[0-9]+(,[0-9]+)+$' "$txt" 2>/dev/null | head -1)
    [ -n "$gen" ] && break
    err=$(grep -iE 'error|panicked|out of memory|failed|killed|limit' "$txt" 2>/dev/null | tail -3 | cut -c1-400)
    say "$k  vram $vram  FAILED rc=$rc"
    say "${err:-$(tail -5 "$txt" 2>/dev/null | cut -c1-400)}"
    c=$((c + 1))
    if [ "$c" -ge "${#configs[@]}" ]; then
      say "stopped at $k"; echo; echo "----- paste from here -----"; cat "$sum"; exit 1
    fi
    say "  retrying with less VRAM for experts"
  done
  res=$(python3 - "$gen" <<'PY'
import gzip, json, sys
a = json.load(gzip.open("bench/p40/needle-ids.json.gz"))["answer"]
g = [int(x) for x in sys.argv[1].split(",")][:16]
ok = any(g[i:i + len(a)] == a for i in range(len(g)))
print("found" if ok else "MISS (first ids: %s)" % g[:10])
PY
)
  line=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/^prompt ([0-9]+) tokens in ([0-9.]+) s \(([0-9.]+) t\/s.*median ([0-9.]+) ms.*/prefill \2 s = \3 t\/s   decode \4 ms/')
  peak=$(grep -oE 'peak [0-9]+ MiB' "$txt" | grep -oE '[0-9]+')
  mem=$(grep -oE 'MemAvailable:[0-9]+' "$run/$name.ram.txt" 2>/dev/null | cut -d: -f2 | sort -n | head -1)
  chunk=$(grep -oE 'chunk plan: [0-9]+ rows' "$txt" | head -1 | grep -oE '[0-9]+')
  faults=$(grep -oE '^major faults: [0-9]+ in the prompt, [0-9]+ in decode' "$txt" | grep -oE '[0-9]+' | tr '\n' '+' | sed 's/+$//')
  note=; [ "$rc" = 3 ] && note="  [THROTTLED]"
  say "$(printf '%-3s  vram %s  %s   peak %s MiB   RAM free min %s MiB   chunk %s   faults %s   code %s%s' \
    "$k" "$vram" "$line" "${peak:-?}" "${mem:-?}" "${chunk:-?}" "${faults:-?}" "$res" "$note")"
done
echo
echo "----- paste from here -----"
cat "$sum"
