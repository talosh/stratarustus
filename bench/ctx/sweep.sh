#!/bin/bash
# Long-context sweep: one `strata-wm generate` per (fixture, arm), sequential, under the GPU lock.
#
# usage: bench/ctx/sweep.sh <run dir> <max new> <arms> <fixture>... [-- ENV=val ...]
#   arms: comma list of mtp | greedy (greedy = WM_SPEC=off)
#   fixture: a .tokens file; its capacity is n + 512 (output headroom), unless CAP_<basename>=N is set.
# Writes <run dir>/raw/<tag>.{log,ids,smi} and appends one TSV row per run to <run dir>/rows.tsv.
# Env: MD (model dir), FIX_HEADROOM (default 512), REPS (default 1; arms interleave per rep).
set -u
cd "$(dirname "$0")/../.."
run=$1; new=$2; arms=$3; shift 3
fx=(); extra=()
while [ $# -gt 0 ]; do [ "$1" = "--" ] && { shift; extra=("$@"); break; }; fx+=("$1"); shift; done
MD=${MD:-/home/agent/Strata-data-qwen4/models/qwen4-35b-a3b}
W="$MD/trunk40-UD-Q6_K_XL.gguf $MD/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
mkdir -p "$run/raw"
[ -f "$run/rows.tsv" ] || printf 'tag\tarm\trep\tneedle\tn\tcap\tprefill_s\tprefill_tps\tnew\tdecode_s\tdecode_tps\twindows\trows\taccepted\tproposed\tdrafter_s\tload_s\tfree_load0\tfree_load1\tfree_gen0\tfree_gen1\tpeak_used0\tpeak_used1\tmaxrss_mib\tpromoted\tids_head\n' > "$run/rows.tsv"
git rev-parse HEAD > "$run/commit.txt"
{ echo "extra: ${extra[*]:-}"; echo "binary: $(sha256sum target/release/strata-wm)"; nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv; } > "$run/config.txt"
for rep in $(seq 1 "${REPS:-1}"); do
for f in "${fx[@]}"; do
  n=$(awk -F, '{print NF}' "$f"); b=$(basename "$f" .tokens)
  capv="CAP_${b//-/_}"; cap=${!capv:-$((n + ${FIX_HEADROOM:-512}))}
  for arm in ${arms//,/ }; do
    tag="$b-$arm-r$rep"; L=$run/raw/$tag.log
    spec=(); [ "$arm" = greedy ] && spec=(WM_SPEC=off)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$run/raw/$tag.smi" 2>/dev/null & smi=$!
    env WM_Q8_PLANES=1 WM_GRAPH=1 WM_MEM_LOG=1 WM_MAX_CTX=$cap "${spec[@]}" "${extra[@]}" \
      /usr/bin/time -f 'maxrss_kb %M' nice flock /mnt/StorageMedia/agent/gpu.lock \
      ./target/release/strata-wm generate --gpus 0,1 --tp --tokens-file "$f" --max-new "$new" $W 2>"$L" >"$run/raw/$tag.ids"
    kill $smi 2>/dev/null; wait $smi 2>/dev/null
    upstream/.venv/bin/python - "$L" "$run/raw/$tag.smi" "$run/raw/$tag.ids" "$tag" "$arm" "$rep" "$n" "$cap" "$f" >> "$run/rows.tsv" <<'EOF'
import re, sys
L, smi, ids, tag, arm, rep, n, cap, fx = sys.argv[1:]
import json, os
sys.path.insert(0, "bench/oracle"); import tok_ids
out = [int(x) for x in open(ids).read().replace("\n", ",").split(",") if x.strip()]
needle = ""
if os.path.exists(fx + ".json"):
    ans = str(json.load(open(fx + ".json"))["answer"])
    tk = tok_ids.load(os.environ.get("TK", "/home/agent/Strata-data-qwen4/packs/qwen4-35b-a3b-ud-q6_k_xl/tokenizer"))
    needle = "ok" if ans in tk.decode(out[:12]) else "MISS"

t = open(L, errors="replace").read()
def g(p, d="", grp=1):
    m = re.search(p, t); return m.group(grp) if m else d
pf = re.search(r"prompt (\d+) tokens in ([\d.]+) s \(([\d.]+) t/s", t)
dw = re.search(r"decode wall: ([\d.]+) s for (\d+) tokens", t)
sp = re.search(r"drafter ([\d.]+) s; \d+ single steps, (\d+) windows, (\d+) rows, (\d+) drafts accepted of (\d+)", t)
fl = re.findall(r"after model load: free MiB (\d+) / (\d+)", t)
fg = re.findall(r"after generation: free MiB (\d+) / (\d+)", t)
cols = [[], []]
for i, line in enumerate(open(smi).read().split()):
    try: cols[i % 2].append(int(line))
    except ValueError: pass
dec_s = float(dw.group(1)) if dw else 0.0; dn = int(dw.group(2)) if dw else 0
row = [tag, arm, rep, needle, n, cap, pf.group(2) if pf else "", pf.group(3) if pf else "", dn, f"{dec_s:.3f}",
       f"{dn / dec_s:.1f}" if dec_s else "", *(sp.groups()[1:] if sp else ["", "", "", ""]), sp.group(1) if sp else "",
       g(r"loaded in ([\d.]+) s"), *(fl[0] if fl else ("", "")), *(fg[-1] if fg else ("", "")),
       max(cols[0], default=""), max(cols[1], default=""), int(g(r"maxrss_kb (\d+)", "0")) // 1024,
       g(r"promoted to resident at (\d+)", "no"), ",".join(open(ids).read().replace("\n", ",").split(",")[:6])]
err = re.search(r"(panic|error|Error)[^\n]*", t)
if err: row[-1] += " ERR:" + err.group(0)[:80]
print("\t".join(map(str, row)))
EOF
    tail -1 "$run/rows.tsv" | cut -f1,4,8,11,14,15,20,21,25
  done
done
done
