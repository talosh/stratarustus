#!/usr/bin/env python3
"""Random requests over HTTP to the Python server and the Rust server, each on a mock engine, compared as a client sees them.

    /nvme/stratarustus-prod/venv/bin/python bench/serve/fuzz_requests.py --n 2500 --seed 1 > fuzz.jsonl
    /nvme/stratarustus-prod/venv/bin/python bench/serve/rust_fuzz_http.py --rust crates/strata-api/target/release/strata-api --work SCRATCH --fuzz fuzz.jsonl --out result.json

For every request: the status; for a refusal the message; for an answer the engine line the server sent (max_new, the sampling words with the engine's own
defaults filled in, the prompt ids). CPU only. Differences are grouped by what differs; --show N prints N examples per group.
"""
import argparse, collections, json, os, subprocess, sys, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--prod", default="/nvme/stratarustus-prod")
ap.add_argument("--rust", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--fuzz", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--py-port", type=int, default=8199)
ap.add_argument("--rs-port", type=int, default=8198)
ap.add_argument("--show", type=int, default=3)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.work, exist_ok=True)
sys.path.insert(0, a.prod + "/terminal"); sys.path.insert(0, a.prod + "/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402
d = a.prod + "/pack/tokenizer"
vocab = json.load(open(d + "/vocab.json"))
tok = Tokenizer(sorted(vocab, key=vocab.get), open(d + "/merges.txt").read().splitlines(), json.load(open(d + "/token_type.json")), pre="qwen4")
script = os.path.join(a.work, "script.json")
json.dump([tok.encode("ok<|im_end|>", parse_special=True)], open(script, "w"))
env = {**os.environ, "MOCK_SCRIPT": script}
subprocess.run([HERE + "/mock_server.sh", "start", a.work + "/py", str(a.py_port)], env=env, check=True, capture_output=True)
os.makedirs(a.work + "/rs", exist_ok=True)
rs_gens = a.work + "/rs/gens.log"
open(rs_gens, "w").close()
rs_env = {**os.environ, "STRATA_API_TOKENIZER": d, "Q4S_MOCK_END_IDS": "248046,248044", "Q4S_MOCK_SCRIPT": script, "Q4S_MOCK_RECORD": rs_gens}
rs_env.pop("STRATA_API_KEY", None)
rs = subprocess.Popen([a.rust, f"127.0.0.1:{a.rs_port}", "qwen4-35b-a3b-mock", "--", "python3", a.prod + "/terminal/tools/q4s_mock_engine.py", "--serve", "--max-ctx", "147456"],
                      env=rs_env, stdout=subprocess.DEVNULL, stderr=open(a.work + "/rust.log", "w"))
DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "top_k": 64.0, "min_p": 0.0, "seed": 0.0, "penalty_last_n": 64.0, "penalty_present": 0.0, "penalty_freq": 0.0, "penalty_repeat": 1.0}


def gen(path, before):
    lines = open(path).read().splitlines()
    if len(lines) <= before:
        return None
    words = lines[-1].split()
    out = {"max_new": float(words[1])}
    for w in words[2:-1]:
        k, _, v = w.partition("=")
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    for k, v in DEFAULTS.items():
        out.setdefault(k, v)
    out["ids"] = words[-1]
    return out


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
            return r.status, None
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)["error"]["message"]
        except Exception:
            return e.code, raw[:120].decode("utf-8", "replace")


def up(port):
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1); return True
        except Exception:
            time.sleep(0.2)
    return False


groups = collections.defaultdict(list)
total = same = 0
try:
    assert up(a.py_port) and up(a.rs_port), "servers did not come up"
    py_gens = a.work + "/py/gens.log"
    for i, line in enumerate(open(a.fuzz)):
        if not line.strip():
            continue
        body = json.loads(line)
        n_py = len(open(py_gens).read().splitlines()) if os.path.exists(py_gens) else 0
        n_rs = len(open(rs_gens).read().splitlines())
        ps, pm = post(a.py_port, body)
        rss, rm = post(a.rs_port, body)
        pg = gen(py_gens, n_py) if ps == 200 else None
        rg = gen(rs_gens, n_rs) if rss == 200 else None
        total += 1
        if ps != rss:
            groups[f"status python {ps} / rust {rss}"].append((i, pm or rm))
        elif ps != 200:
            if pm != rm:
                groups[f"{ps} message differs"].append((i, f"python: {pm!r}\n      rust:   {rm!r}"))
            else:
                same += 1
        elif pg != rg:
            keys = sorted(k for k in set(pg or {}) | set(rg or {}) if (pg or {}).get(k) != (rg or {}).get(k))
            groups["engine line differs: " + ",".join(keys)].append((i, " | ".join(f"{k}: py={(pg or {}).get(k)!r} rs={(rg or {}).get(k)!r}"[:150] for k in keys)))
        else:
            same += 1
finally:
    rs.terminate()
    subprocess.run([HERE + "/mock_server.sh", "stop", a.work + "/py"], capture_output=True)
print(f"{same}/{total} equal")
for g, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"\n{len(items):5d}  {g}")
    for i, note in items[: a.show]:
        print(f"        #{i}: {str(note)[:300]}")
json.dump({"equal": same, "total": total, "groups": {g: [i for i, _ in items] for g, items in groups.items()}}, open(a.out, "w"), indent=1)
