#!/usr/bin/env bash
# a session: FROM tokens read, then replies of 96 tokens and additions in turn, by settings in turn: session.sh SUFFIX "A=1 B=2,A=2 .." [ROUNDS] ; STEPS=ADD:REPLY,.. AS=5000: as two RTX 5000s
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp) O=$(mktemp); trap 'rm -f $U $O' EXIT; cp ${USES:-runs/uses-frozen.f32} $U
D=${STEPS:-256:96,512:96,1024:96,2048:96,4096:96,256:96,512:96,1024:96,2048:96,4096:96,256:96,512:96,1024:96}
export WM_NVLINK=0 WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_MARGIN_MIB=320 WM_NEMO_CUTS=0.4,0.9
[ "$AS" = 5000 ] && . scratch/as5000.sh
timeout ${LIMIT:-290} bin/nemo_run.$1 --uses $U --ctx ${CTX:-144384} --turn ${FROM:-16384} --steps $D --rounds ${3:-2} --drafts ${DRAFTS:-5} --sweep "${2:-X=1}" --ids @${TEXT:-runs/deep131072.ids} $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -E '^round|^  step|rror|panic' > $O
[ -n "$KEEP" ] && cp $O $KEEP
python3 -I - $O <<'PY'
import re,sys,collections
d=collections.OrderedDict()
for l in open(sys.argv[1]):
    m=re.match(r"round \d+ session \[(.*?)\] replies (\d+) ms, additions (\d+) ms: (.*)",l)
    if not m:
        if "step" not in l[:7]: print(l[:200].rstrip())
        continue
    e=d.setdefault(m[1],[[],[],collections.OrderedDict(),[]]); e[0].append(int(m[2])); e[1].append(int(m[3]))
    for x in m[4].split():
        a,b,w=x.split(":"); e[2].setdefault(int(a),[]).append(int(b)); e[3].append(float(w))
f=lambda v: sum(v)/len(v)
for s,(r,a,by,w) in d.items():
    print(f"{s:44} replies {f(r):5.0f} ms ({min(r)}-{max(r)}), windows {f(w):.2f} ms; additions {f(a):5.0f} ({min(a)}-{max(a)}): "+"  ".join(f"{n}: {f(v):.0f}" for n,v in sorted(by.items())))
PY
