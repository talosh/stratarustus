#!/usr/bin/env python3
"""G1: do the Rust server's prompt token ids equal the Python server's, request by request?

Each request of the corpus is posted to the real Python server (bench/serve/mock_server.sh: production code, mock engine, no GPU); the
GEN line it sends to the engine is recorded (gens.log: the ids are its last field). The same request goes through
`strata-api --prepare` (the code that serves). Equal ids = the engine would get the same prompt. A request Python refuses (HTTP 4xx)
must be refused by Rust too.

    rust_corpus_check.py --url http://127.0.0.1:8099 --gens OUT/gens.log --rust crates/strata-api/target/release/strata-api \
        --tokenizer /path/to/pack/tokenizer --out result.json [--extra corpus.jsonl ...]
"""
import argparse, json, os, random, subprocess, sys, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--gens", required=True)
ap.add_argument("--rust", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--extra", nargs="*", default=[], help="files with one request (JSON) per line, added to the built-in corpus")
ap.add_argument("--long-tokens", type=int, default=60000)
a = ap.parse_args()
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import corpus_requests
C = [c for c in corpus_requests.build(a.long_tokens) if not c.get('norm_only')]

for path in a.extra:
    for j, line in enumerate(open(path)):
        if line.strip():
            C.append({"name": f"{os.path.basename(path)}#{j}", "req": json.loads(line)})


def gens_count():
    return sum(1 for _ in open(a.gens))

results, py, py_ms = [], [], []
for c in C:
    before = gens_count()
    t0 = time.perf_counter()
    body = json.dumps(c.get("py", c["req"])).encode()
    try:
        r = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600)
        code = r.status; r.read()
    except urllib.error.HTTPError as e:
        code = e.code; e.read()
    ids = None
    py_ms.append((time.perf_counter() - t0) * 1e3)
    if code == 200:
        time.sleep(0.02)
        lines = open(a.gens).read().splitlines()
        assert len(lines) == before + 1, (c["name"], before, len(lines))
        ids = [int(x) for x in lines[-1].split()[-1].split(",")]
    py.append((code, ids))

proc = subprocess.run([a.rust, "--prepare"], input="\n".join(json.dumps(c["req"]) for c in C) + "\n", capture_output=True, text=True, env={**os.environ, "STRATA_API_TOKENIZER": a.tokenizer})
rs = [json.loads(l) for l in proc.stdout.splitlines()]
if len(rs) != len(C):
    print("rust answered", len(rs), "of", len(C), proc.stderr[-500:]); sys.exit(2)

summary, bad = [], 0
for c, (code, ids), r in zip(C, py, rs):
    if code == 200:
        ok = "ids" in r and r["ids"] == ids
        note = "" if ok else (r.get("error") or f"first diff at {next((i for i, (x, y) in enumerate(zip(r['ids'], ids)) if x != y), min(len(r['ids']), len(ids)))} (rust {len(r['ids'])} ids, python {len(ids)})")
    else:
        ok = "error" in r
        note = "" if ok else f"python refused ({code}), rust accepted"
    bad += not ok
    pm = py_ms[len(summary)]
    summary.append({"name": c["name"], "python": code, "tokens": len(ids) if ids else None, "same": ok, "note": note, "python_ms": round(pm, 1), "rust_ms": round(r.get("ms", 0), 2)})
    print(("ok   " if ok else "DIFF ") + f"{c['name']:30s} py={code} tokens={len(ids) if ids else '-':>6} python {pm:8.1f} ms   rust {r.get('ms', 0):8.2f} ms {note}")
json.dump({"requests": len(C), "different": bad, "results": summary}, open(a.out, "w"), indent=1)
print(f"\n{len(C) - bad}/{len(C)} equal")
sys.exit(1 if bad else 0)
