#!/usr/bin/env bash
# P023 on the P40: what each way of saving VRAM costs in speed (Q6, 1 + 8 x ROUNDS runs, ROUNDS default 3).
#   bench/p40/p023.sh <model dir>
set -uo pipefail
cd "$(dirname "$0")/../.."
[ $# = 1 ] || { sed -n 2,3p "$0"; exit 2; }
M=${1%/}
trunk=$M/trunk40-UD-Q6_K_XL.gguf ple=$M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
for f in "$trunk" "$ple" target/p40/release/strata-wm; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }; done
bench/p40/pin_check.sh || exit 1
ROUNDS=${ROUNDS:-3}
P=bench/m5/prompts/ctx-1900.ids
run=bench/runs/p40-p023-vram-$(date +%Y%m%d-%H%M)
mkdir -p "$run/raw"
log=$run/results.tsv
: > "$log"

#        name        vram   fixed   ram  chunk
arms=( "today       19.00  0.9300  7.3  -"
       "cache-1.0   18.67  0.9464  7.3  -"
       "cache-0.65  18.32  0.9645  7.3  -"
       "chunk-1024  19.00  0.9300  7.3  1024"
       "chunk-512   19.00  0.9300  7.3  512"
       "experts-1G  18.00  0.9261  8.3  -"
       "experts-2G  17.00  0.9218  9.3  -"
       "cache+chunk 18.32  0.9645  7.3  1024" )

go() { # <run name> <ple rows: file or empty> <vram> <fixed> <ram> <chunk>; sets $rc and $txt
  local name=$1 rows=$2 vram=$3 fixed=$4 ram=$5 chunk=$6 extra=()
  [ "$chunk" = - ] || extra=("WM_PREFILL_CHUNK=$chunk")
  txt=$run/$name.txt rc=0
  env "${extra[@]}" WM_PLE_WARM="$rows" WM_EXPERT_AHEAD=1 WM_PLE_AHEAD=1 WM_PS=1 WM_Q8_PLANES=1 WM_PF_TIME=1 \
    bench/p40/run.sh "$run" "$name" generate --tp --gpus '{gpu}' --tokens-file "$P" --max-new 128 \
    --expert-vram "$vram" --expert-ram "$ram" --expert-fixed "$fixed" \
    --expert-profile bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt "$trunk" "$ple" >/dev/null || rc=$?
}

echo "priming run: finds the 128 tokens every run will generate"
go prime "" 19.00 0.9300 7.3 -
gen=$(grep -E '^[0-9]+(,[0-9]+)+$' "$txt" 2>/dev/null | head -1)
if [ -z "$gen" ]; then echo "priming run failed (rc $rc):"; tail -5 "$txt"; exit 1; fi
rows=$PWD/$run/raw/rows.ids
printf '%s,%s\n' "$(tr -d '\n' < "$P" | sed 's/,*$//')" "$gen" > "$rows"

for r in $(seq "$ROUNDS"); do
  order=("${arms[@]}")
  if (( r % 2 == 0 )); then order=(); for ((i = ${#arms[@]} - 1; i >= 0; i--)); do order+=("${arms[i]}"); done; fi
  for a in "${order[@]}"; do
    read -r arm vram fixed ram chunk <<< "$a"
    go "$arm-$r" "$rows" "$vram" "$fixed" "$ram" "$chunk"
    line=$(grep -E '^prompt [0-9]+ tokens' "$txt" | sed -E 's/^prompt ([0-9]+) tokens in ([0-9.]+) s.*median ([0-9.]+) ms.*/\2 \3/')
    peak=$(grep -oE 'peak [0-9]+ MiB' "$txt" | grep -oE '[0-9]+')
    faults=$(grep -oE '^major faults: [0-9]+ in the prompt, [0-9]+ in decode' "$txt" | grep -oE '[0-9]+' | tr '\n' '+' | sed 's/+$//')
    out=$(grep -E '^[0-9]+(,[0-9]+)+$' "$txt" | head -1)
    ids=same; [ "$out" = "$gen" ] || ids=DIFFERENT
    if [ -z "$line" ]; then
      echo "round $r  $arm  FAILED rc=$rc: $(grep -v '^$' "$txt" | tail -3 | cut -c1-300)"
      printf '%s\t%s\tfailed\n' "$arm" "$r" >> "$log"; continue
    fi
    note=; [ "$rc" = 3 ] && note="  [THROTTLED]"
    read -r ps dec <<< "$line"
    echo "round $r  $(printf '%-11s' "$arm")  peak ${peak:-?} MiB  prompt $ps s  decode $dec ms  faults ${faults:-?}  ids $ids$note"
    printf '%s\t%s\tok\t%s\t%s\t%s\t%s\n' "$arm" "$r" "${peak:-0}" "$ps" "$dec" "$ids" >> "$log"
  done
done

echo
echo "----- paste from here -----"
python3 - "$log" "$(git rev-parse --short HEAD)" <<'PY' | tee "$run/summary.txt"
import statistics as st, sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]
names = ["today", "cache-1.0", "cache-0.65", "chunk-1024", "chunk-512", "experts-1G", "experts-2G", "cache+chunk"]
m = {}
for n in names:
    ok = [r for r in rows if r[0] == n and r[2] == "ok"]
    if ok:
        m[n] = (max(int(r[3]) for r in ok), st.median(float(r[4]) for r in ok), st.median(float(r[5]) for r in ok),
                len(ok), sum(r[6] != "same" for r in ok))
print(f"vram sweep  Q6  commit {sys.argv[2]}  1900-token prompt + 128, medians")
print(f"{'config':11}  {'peak MiB':>8} {'saved':>9}  {'prompt t/s':>10} {'':>6}  {'decode ms':>9} {'':>6}  runs  ids")
b = m.get("today")
for n in names:
    if n not in m:
        print(f"{n:11}  failed")
        continue
    peak, ps, dec, k, bad = m[n]
    t = 1900 / ps
    saved = f"{b[0] - peak:+d}" if b and n != "today" else ""
    dp = f"{100 * (t / (1900 / b[1]) - 1):+.1f}%" if b and n != "today" else ""
    dd = f"{100 * (dec / b[2] - 1):+.1f}%" if b and n != "today" else ""
    print(f"{n:11}  {peak:8d} {saved:>9}  {t:10.0f} {dp:>6}  {dec:9.2f} {dd:>6}  {k:4d}  {'same' if not bad else f'DIFFERENT x{bad}'}")
PY
