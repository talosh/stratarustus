#!/usr/bin/env bash
# what a request adds to a conversation: 16K tokens read, then pieces of 256 .. 4096 twice, by settings in turn: adds.sh SUFFIX "A=1 B=2,A=2 .." [ROUNDS] ; AS=5000: as two RTX 5000s
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) I=$(mktemp) O=$(mktemp); trap 'rm -f $U $I $O' EXIT; cp runs/uses-frozen.f32 $U; S=${PARTS:-256,512,1024,2048,4096}; B=${FROM:-16384}
n=0; for x in ${S//,/ }; do n=$((n + x)); done; cut -d, -f1-$((B + 2 * n + 1)) runs/deep131072.ids > $I
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9
[ "$AS" = 5000 ] && . scratch/as5000.sh
WM_PARTS=$B,$S,$S timeout ${LIMIT:-290} bin/nemo_run.$1 --uses $U --ctx ${CTX:-144384} --read 16384 --rounds ${3:-2} --sweep "${2:-X=1}" --ids @$I $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|^  from|rror|panic' > $O
[ -n "$KEEP" ] && cp $O $KEEP
python3 - $O $B <<'PY'
import re,sys,collections
d=collections.OrderedDict(); cur=[]
for l in open(sys.argv[1]):
    m=re.search(r"from (\d+): (\d+) tokens in (\d+) ms",l)
    if m:
        if int(m[1])>=int(sys.argv[2]): cur.append((int(m[2]),int(m[3])))
        continue
    m=re.match(r"round \d+ prompt \d+ \[(.*?)\]",l)
    if not m: print(l[:200].rstrip()); continue
    e=d.setdefault(m[1],collections.OrderedDict())
    for n,ms in cur: e.setdefault(n,[]).append(ms)
    cur=[]
for s,e in d.items(): print(f"{s:52} "+"  ".join(f"{n}: {sum(v)/len(v):5.0f} ({min(v)}-{max(v)})" for n,v in e.items())+f"   sum {sum(sum(v)/len(v) for v in e.values()):.0f}")
PY
