#!/usr/bin/env bash
# NM113: replies drawn at temperature 1 (min_p 0.005, top 64) to the prompts of yield.ids, then what model and drafter say at every position: qrec.sh SUFFIX [TOKENS]
cd /nvme/strata-nemochonk; M=models/unsloth-q8kxl; U=$(mktemp); trap 'rm -f $U' EXIT; cp runs/uses-frozen.f32 $U
export WM_NEMO_KEEP=/dev/shm/nemo-q8kxl.experts WM_NEMO_CARD_MIB=16384 WM_NVLINK=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WM_NEMO_PLACE=0
AFTER=822,1339,1230,1654,41,41,33,57,34,41,45,31
if [ ! -s runs/yield1.ids ]; then
  mapfile -t P < <(python3 -I -c '
after=[int(v) for v in "'$AFTER'".split(",")]
for l,a in zip(open("/nvme/strata-nemochonk/runs/yield.ids"),after): print(",".join(l.split()[1].split(",")[:a+1]))')
  A=(); for p in "${P[@]}"; do A+=(--ids "$p"); done
  WM_NEMO_SAMPLE=1:64:1:0.005 bin/nemo_run.$1 --uses $U --drafts 2 --rounds 1 --gen ${2:-800} "${A[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf > runs/yield1.log 2>&1
  python3 -I - "${P[@]}" <<'PY'
import sys
P=sys.argv[1:]; R=[l.split()[1] for l in open("/nvme/strata-nemochonk/runs/yield1.log") if l.startswith("ids ")]
assert len(P)==len(R),(len(P),len(R))
with open("/nvme/strata-nemochonk/runs/yield1.ids","w") as f:
    for p,r in zip(P,R):
        r=r.split(","); r=r[:r.index("2")] if "2" in r else r
        f.write("x "+p+","+",".join(r)+"\n"); print(len(p.split(",")),len(r),end="; ")
print()
PY
fi
rm -f runs/qrec.bin; A=(); while read -r n ids; do A+=(--ids "$ids"); done < runs/yield1.ids
WM_QREC=runs/qrec.bin bin/nemo_run.$1 --uses $U --after $AFTER --drafts 2 --rows 0 --rounds 1 "${A[@]}" $M/NemoChonk*-0000?-of-00002.gguf $M/mtp-*.gguf 2>&1 | grep -vE '^\[nemo\]' | tail -3; ls -la runs/qrec.bin
