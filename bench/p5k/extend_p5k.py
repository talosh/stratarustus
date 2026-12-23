#!/usr/bin/env python3
"""UP5K-5 on the real engine: a generation job that meets its limit and is continued gives the text of an uninterrupted one, and reads nothing again.

    extend_p5k.py <strata-wm> <out.json>      ($FX fixtures, $MD model directory; production's env from the caller)
"""
import json, os, subprocess, sys, time

FX, MD = os.environ["FX"], os.environ["MD"]
toks = lambda f: [int(x) for x in open(f"{FX}/{f}").read().replace("\n", ",").split(",") if x.strip()]
prompt, other = toks("mix-8k.tokens")[:6000], toks("src/src-8k.tokens")[:2000]
exe, out = sys.argv[1:3]
p = subprocess.Popen([exe, "--serve", "--max-context", "147456", "--no-embed", f"{MD}/trunk40-UD-Q6_K_XL.gguf",
                      f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=open(out + ".log", "w"), text=True, bufsize=1)


def ask(line, first):
    got, ack = [], None
    p.stdin.write(line + "\n"), p.stdin.flush()
    for l in p.stdout:
        w = l.split()
        if w and w[0] == "JACK":
            ack = [int(x) for x in w[2:]]
        if w and w[0] == "JT":
            got.append((int(w[2]), time.monotonic()))
        if w and w[0] in ("JERR", "ERR"):
            raise SystemExit(l)
        if w and w[0] == first:
            return got, ack, w
    raise SystemExit("engine gone")


def gen(name, n, ids, keys=""):
    t = time.monotonic()
    got, ack, done = ask(f"JOB {name} gen {n} {keys}{','.join(map(str, ids))}", "JDONE")
    return {"ids": [i for i, _ in got], "reused": ack[1], "total": ack[2], "end": done[-1], "first_s": round(got[0][1] - t, 3),
            "tps": round((len(got) - 1) / (got[-1][1] - got[0][1]), 1)}


for l in p.stdout:
    if l.startswith("READY"):
        break
ok = True
R = {}
whole = gen("a", 360, prompt)                                     # greedy
ask(f"JOB x prefill {','.join(map(str, other))}", "JDONE")        # another session: nothing of the first is left
a = gen("b", 120, prompt)
b = gen("bc1", 120, prompt + a["ids"])
c = gen("bc2", 120, prompt + a["ids"] + b["ids"])
joined = a["ids"] + b["ids"] + c["ids"]
R["first_diff"] = next((i for i, (x, y) in enumerate(zip(joined, whole["ids"])) if x != y), None)
for k, v in (("whole", whole), ("a", a), ("bc1", b), ("bc2", c)):
    R[k] = {x: y for x, y in v.items() if x != "ids"}
R["same_text"] = joined == whole["ids"]
R["nothing_read_again"] = b["reused"] == b["total"] - 1 and c["reused"] == c["total"] - 1
_, _, stat = ask("JSTAT", "JS")
R["pool_after"] = next(x for x in stat if x.startswith("pool="))
ask(f"JOB y prefill {','.join(map(str, other))}", "JDONE")        # the kept session makes room for the next job
R["pool_next"] = next(x for x in ask("JSTAT", "JS")[2] if x.startswith("pool="))
R["one_session"] = R["pool_next"].count(":") == 1
p.stdin.write("QUIT\n"), p.stdin.flush()
R["rc"] = p.wait(timeout=60)
json.dump(R, open(out, "w"), indent=1)
for k, v in R.items():
    print(k, v)
ok = R["same_text"] and R["nothing_read_again"] and R["one_session"] and R["rc"] == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
