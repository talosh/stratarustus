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
C = corpus_requests.build(a.long_tokens)

for path in a.extra:
    for j, line in enumerate(open(path)):
        if line.strip():
            C.append({"name": f"{os.path.basename(path)}#{j}", "req": json.loads(line)})


def gens_count():
    return sum(1 for _ in open(a.gens))

results, py, py_ms, gen_words = [], [], [], {}
ENGINE_DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "top_k": 64.0, "min_p": 0.0, "seed": 0.0, "penalty_last_n": 64.0, "penalty_present": 0.0, "penalty_freq": 0.0, "penalty_repeat": 1.0, "pen_from": -1.0}


def gen_keys(words):
    """max_new and the GEN keys as the engine reads them: numbers as numbers, the engine's own defaults filled in
    (serve.rs parse_gen), so a key one side leaves out and the other writes at its default compares equal."""
    out = {"max_new": float(words[0])}
    for w in words[1:]:
        k, v = w.split("=", 1)
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    for k, v in ENGINE_DEFAULTS.items():
        out.setdefault(k, v)
    return out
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
        gen_words[len(py)] = lines[-1].split()[1:-1]          # max_new and the key=value words
    py.append((code, ids))

proc = subprocess.run([a.rust, "--prepare"], input="\n".join(json.dumps(c["req"]) for c in C) + "\n", capture_output=True, text=True, env={**os.environ, "STRATA_API_TOKENIZER": a.tokenizer})
rs = [json.loads(l) for l in proc.stdout.splitlines()]
if len(rs) != len(C):
    print("rust answered", len(rs), "of", len(C), proc.stderr[-500:]); sys.exit(2)

summary, bad = [], 0
for c, (code, ids), r in zip(C, py, rs):
    if code == 200:
        ok = "ids" in r and r["ids"] == ids
        if ok and "gen" in r and c.get("py", c["req"]) == c["req"]:      # (a request sent to Python without keys its mock engine refuses has no GEN to compare)
            rw = r["gen"].split()[1:]       # drop "GEN"
            pw = gen_words[len(summary)]
            if gen_keys(rw) != gen_keys(pw):
                ok = False
                gen_note = f"GEN differs: python {' '.join(pw)} | rust {' '.join(rw)}"
        note = "" if ok else (r.get("error") or locals().get("gen_note") or f"first diff at {next((i for i, (x, y) in enumerate(zip(r['ids'], ids)) if x != y), min(len(r['ids']), len(ids)))} (rust {len(r['ids'])} ids, python {len(ids)})")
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
