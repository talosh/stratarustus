#!/usr/bin/env python3
"""Loop sizes and instruction mix of kernels in an sm_61 SASS listing (no GPU needed).

usage: nvcc -O3 -std=c++17 -arch=sm_61 -cubin -o x.cubin crates/wm-cuda/kernels/prefill.cu
       cuobjdump -sass x.cubin | sass_loops.py [regex on the demangled kernel name]

Per kernel: the innermost-to-outermost backward branches (loops), largest first, with the code bytes they span (Pascal:
three 8-byte instructions share one 8-byte control word, so 10.67 bytes per instruction) and the counts per class.
"""
import re, subprocess, sys, collections

pat = re.compile(sys.argv[1] if len(sys.argv) > 1 else ".")
txt = sys.stdin.read()
CLS = [("dot", r"^(VDP4|IDP4A|VMAD|IDP|VDP)"), ("lds", r"^LDS"), ("sts", r"^STS"), ("ldg", r"^(LDG|LD |LD\.|LDC|TLD|SULD)"), ("stg", r"^(STG|ST |ST\.|SUST)"),
       ("i2f", r"^(I2F|F2I|F2F)"), ("fp", r"^(FFMA|FMUL|FADD|RRO|MUFU|FMNMX)"), ("sync", r"^(BAR|SYNC|SSY|MEMBAR|DEPBAR)"), ("bra", r"^(BRA|BRK|PBK|EXIT|NOP|CAL|RET)"),
       ("shfl", r"^SHFL")]
funcs = re.split(r"\n\s*Function : ", txt)[1:]
names = [f.split("\n", 1)[0].strip() for f in funcs]
dem = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
for f, d in zip(funcs, dem):
    d = re.sub(r"\(anonymous namespace\)::|_GLOBAL__N__\w+::|^void ", "", d)
    d = re.sub(r"\(unsigned char const.*|\(float.*|\(int const.*", "", d)
    if not pat.search(d):
        continue
    ins = []
    for m in re.finditer(r"/\*([0-9a-f]{4,})\*/\s+((?:@!?\w+\s+)?)([A-Z][\w.]*)([^;]*);", f):
        ins.append((int(m.group(1), 16), m.group(3), m.group(4)))
    loops = []
    for a, op, rest in ins:
        if op.startswith("BRA"):
            t = re.search(r"0x([0-9a-f]+)", rest)
            if t and int(t.group(1), 16) < a:
                loops.append((int(t.group(1), 16), a))
    total = ins[-1][0] + 8 if ins else 0
    print(f"{d}  code {total} B")
    for lo, hi in sorted(set(loops), key=lambda l: l[0] - l[1])[:3]:
        body = [x for x in ins if lo <= x[0] <= hi]
        if len(body) < 12:
            continue
        c = collections.Counter()
        for _, op, _ in body:
            for n, r in CLS:
                if re.match(r, op):
                    c[n] += 1
                    break
            else:
                c["int"] += 1
        print(f"    loop {lo:#06x}..{hi:#06x} {hi - lo + 8:6d} B {len(body):5d} ins  " + " ".join(f"{k} {v}" for k, v in c.most_common()))
