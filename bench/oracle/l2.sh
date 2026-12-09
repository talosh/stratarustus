#!/bin/bash
# L2 check (CORRECTNESS.md): the CPU reference forward (wm-ref) against a deterministic oracle dump on the same tokens.
#   bench/oracle/l2.sh <name> <gpu> <max-new> <text | @file>
# Writes bench/oracle/out/<name> (oracle) and bench/oracle/out/<name>-wmref, then prints oracle-compare.
set -e
cd "$(dirname "$0")/../.."
NAME=$1 GPU=$2 NEW=$3 TEXT=$4
CFG=bench/configs/ref-q6-2x.json
M=/home/agent/Strata-data-qwen4/models/qwen4-35b-a3b
bench/oracle/dump.sh "$NAME" "$CFG" "$GPU" "$NEW" "$TEXT" > /dev/null
O=bench/oracle/out/$NAME
upstream/.venv/bin/python - "$O" > "$O/seq.txt" <<'PY'
import struct, sys
o = sys.argv[1]
p = [int(x) for x in open(o + '/tokens.txt').read().split(',')]
b = open(o + '/taps.bin', 'rb').read(); n, nt = struct.unpack_from('<2i', b, 8); i = 16 + 4 * nt; last = {}
while i < len(b):
    pos, tok = struct.unpack_from('<2i', b, i); last[pos] = tok; i += 8 + nt * n * 4
seq = p[:min(last)] + [last[k] for k in sorted(last)]
assert seq[:len(p)] == p, "the oracle's tapped input tokens disagree with the prompt"
print(','.join(map(str, seq)))
PY
echo "$(tr ',' '\n' < $O/seq.txt | wc -l) tokens"
mkdir -p "$O-wmref"
./target/release/strata-wm ref-forward "$O-wmref" --tokens-file "$O/seq.txt" $M/trunk40-UD-Q6_K_XL.gguf \
    $M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf 2> "$O-wmref/../$NAME-wmref.log" || { tail "$O-wmref/../$NAME-wmref.log"; exit 1; }
./target/release/strata-wm oracle-compare "$O" "$O-wmref"
