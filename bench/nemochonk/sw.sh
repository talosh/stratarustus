#!/usr/bin/env bash
# settings in turn within one process: sw.sh SUFFIX LENGTH CHUNKS "A=1 B=2,A=2 .." [ROUNDS] ; AS=5000: as two RTX 5000s; FROM=first token of the text
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp); trap 'rm -f $U $I' EXIT; cp runs/uses-frozen.f32 $U; F=${FROM:-0}
cut -d, -f$((F + 1))-$((F + $2)) runs/deep131072.ids > $I
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9
[ "$AS" = 5000 ] && . scratch/as5000.sh
timeout ${LIMIT:-290} bin/nemo_run.$1 --uses $U --ctx ${CTX:-144384} --read $3 --rounds ${5:-2} --sweep "$4" --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|rror|panic' > ${TMPDIR:-/tmp}/sw.$$
python3 - ${TMPDIR:-/tmp}/sw.$$ <<'PY'
import re,sys,collections
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    m=re.match(r"round (\d+) chunks of (\d+) prompt \d+ \[(.*?)\]: (\d+) tokens at (\d+) t/s",l)
    if not m: print(l[:200].rstrip()); continue
    d.setdefault((int(m[2]),m[3]),[]).append(int(m[5]))
for (c,s),v in d.items(): print(f"{c:6} {s:60} {' '.join(map(str,v))}   mean {sum(v)/len(v):.0f}")
PY
rm -f ${TMPDIR:-/tmp}/sw.$$
