#!/usr/bin/env bash
# Ultra: expert misses by float SSE / int16 SSE / scalar / PCIe copy, and the DMTP5 drafter. Interleaved, second round reversed.
# Usage: ultra_ab.sh OUTDIR [chonk.py args, e.g. --card-mib 16384]   (ARMS="sse41 sse41i" picks variants)
set -u
OUT=$1; shift; R=/nvme/strata-nemochonk; cd "$(dirname "$0")"; mkdir -p "$OUT"
ARMS=${ARMS:-sse41 sse41i scalar pcie mtp}; REV=$(tr ' ' '\n' <<<"$ARMS" | tac | xargs)
one() { # variant round
  local e=() x=()
  case $1 in
    sse41|sse41i|scalar) e=(NCX_CPU_ISA=$1);;
    pcie) x=(-- --cpu-experts 0);;
    mtp) e=(NCX_SPEC_MTP=1 NCX_CPU_ISA=sse41); x=(-- --dmtp5 $R/models/NemoChonk-Nano-95B-A7B-DMTP5.strata);;
  esac
  echo "=== $1 round $2 $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  env "${e[@]}" $R/venv/bin/python chonk.py ultra --label "$1-r$2" --out "$OUT" "${ARGS[@]}" "${x[@]}" 2>&1 | grep -vE '^/nvme|^stub' | cut -c1-300
}
ARGS=("$@")
for v in $ARMS; do one $v 1; done
for v in $REV; do one $v 2; done
