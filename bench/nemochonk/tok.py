#!/usr/bin/env python3
"""Text to NemoChonk token ids (tekken.json, ranks merged lowest first).
tok.py chat NAME... < lines "name<TAB>prompt"   -> "name id id .." with the chat template at low effort
tok.py text NAME FROM N FILE                     -> "name FROM id id .." (N ids of the file, for nemo_kl --texts)"""
import json, base64, re, sys
T = json.load(open("/nvme/strata-nemochonk/models/tokenizer/tekken.json"))
NS = T["config"]["default_num_special_tokens"]
R = {base64.b64decode(v["token_bytes"]): v["rank"] for v in T["vocab"][: T["config"]["default_vocab_size"] - NS]}
import unicodedata as U
def ranges(c):
    o, a = [], None
    for i in range(0x30000):
        k = U.category(chr(i)); ok = k == c or len(c) == 1 and k[0] == c
        if ok and a is None: a = i
        if not ok and a is not None: o.append((a, i - 1)); a = None
    return "".join(re.escape(chr(a)) + ("-" + re.escape(chr(b)) if b > a else "") for a, b in o)
def python_pattern(p):
    """\\p{X} spelled out: Python's re does not know it."""
    o, i, inside, seen = "", 0, False, {}
    while i < len(p):
        if p[i:i + 3] == "\\p{":
            c = p[i + 3:p.index("}", i)]; seen.setdefault(c, ranges(c)); o += seen[c] if inside else f"[{seen[c]}]"; i += 4 + len(c); continue
        if p[i] == "\\": o += p[i:i + 2]; i += 2; continue
        inside = p[i] == "[" or inside and p[i] != "]"; o += p[i]; i += 1
    return o
P = re.compile(python_pattern(T["config"]["pattern"]))
def bpe(b):
    p = [b[i:i + 1] for i in range(len(b))]
    while len(p) > 1:
        r, i = min((R.get(p[i] + p[i + 1], 1 << 30), i) for i in range(len(p) - 1))
        if r == 1 << 30: break
        p[i:i + 2] = [p[i] + p[i + 1]]
    return [R[x] + NS for x in p]
C = {}
def enc(s):
    o = []
    for w in P.findall(s):
        if w not in C: C[w] = bpe(w.encode())
        o += C[w]
    return o
if __name__ == "__main__":
    if sys.argv[1] == "chat":
        for l in sys.stdin:
            n, p = l.rstrip("\n").split("\t")
            print(n, *([1, 36] + enc('{"reasoning_effort": "low"}') + [37, 3] + enc(p) + [4]))
    else:
        _, _, name, a, n, f = sys.argv
        print(name, a, *([1] + enc(open(f, errors="replace").read(400000)))[: int(n)])
