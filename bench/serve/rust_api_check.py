#!/usr/bin/env python3
"""Do the Rust and the Python server answer every API the same way, whole bodies and every stream event?

Both servers run on upstream's mock engine with the same scripts of token ids. A case is (name, path, body, [script per engine pass]). It is sent to
both as JSON and as a stream. Compared: the status, the whole JSON body or the list of stream events (ids, times and speeds blanked), and the lines
each server sent to the engine (limit and prompt ids). The case lists are in `api_cases.py`. No GPU.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--prod", required=True, help="a directory with terminal/ (patched), pack/ and venv/")
ap.add_argument("--rust", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--set", default="chat", help="comma-separated case sets of api_cases.py")
ap.add_argument("--only")
ap.add_argument("--py-port", type=int, default=8171)
ap.add_argument("--rs-port", type=int, default=8195)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, a.prod + "/terminal", a.prod + "/terminal/tools"]
from strata_tokenizer import Tokenizer  # noqa: E402
import api_cases  # noqa: E402
d = a.prod + "/pack/tokenizer"
vocab = json.load(open(d + "/vocab.json"))
tok = Tokenizer(sorted(vocab, key=vocab.get), open(d + "/merges.txt").read().splitlines(), json.load(open(d + "/token_type.json")), pre="qwen4")
cases = [c for s in a.set.split(",") for c in api_cases.SETS[s] if not a.only or any(x in c[0] for x in a.only.split(","))]
ids = lambda x: x if isinstance(x, list) else tok.encode(x, parse_special=True)
os.makedirs(a.work + "/rs", exist_ok=True)
script = a.work + "/script.json"
runs = [(c, s) for c in cases for s in ((False, True) if isinstance(c[2], dict) and "stream" not in c[2] else (None,))]
json.dump([ids(p) for c, _ in runs for p in c[3]] or [[248046]], open(script, "w"))
env = {**os.environ, "MOCK_SCRIPT": script}
subprocess.run([HERE + "/mock_server.sh", "start", a.work + "/py", str(a.py_port)], env={**env, "STRATA_PROD": a.prod}, check=True, capture_output=True)
logs = {"python": a.work + "/py/gens.log", "rust": a.work + "/rs/gens.log"}
open(logs["rust"], "w").close()
rs = subprocess.Popen([a.rust, f"127.0.0.1:{a.rs_port}", "qwen4-35b-a3b-mock", "--", "python3", a.prod + "/terminal/tools/q4s_mock_engine.py", "--serve", "--max-ctx", "147456"],
                      env={**os.environ, "STRATA_API_TOKENIZER": d, "Q4S_MOCK_END_IDS": "248046,248044", "Q4S_MOCK_SCRIPT": script, "Q4S_MOCK_RECORD": logs["rust"],
                           "STRATA_SEAMLESS_DIR": a.work + "/rs/seamless"}, stdout=open(a.work + "/rust.log", "w"), stderr=subprocess.STDOUT)
ID = re.compile(r"^(chatcmpl|call|toolu|msg|req|resp|rs|fc|ctc|tsc)[-_][0-9a-fx-]+$")


def blank(v, key=None):
    if key in ("created", "created_at", "completed_at") and isinstance(v, (int, float)):
        return "<time>"
    if key == "timings" and isinstance(v, dict):
        return {k: (x if k in ("cache_n", "prompt_n", "predicted_n", "draft_n", "draft_n_accepted") else "<speed>") for k, x in v.items()}
    if isinstance(v, dict):
        return {k: blank(x, k) for k, x in v.items()}
    if isinstance(v, list):
        return [blank(x) for x in v]
    if isinstance(v, str) and (v == "invalid request body" or re.search(r"line \d+ column \d+ \(char \d+\)$", v) and not v.startswith("model did")):
        return "<not JSON>"                           # each JSON reader has its own words
    if isinstance(v, str) and v.startswith("model did not return valid JSON: ") and "duplicate" not in v:
        return "model did not return valid JSON: <the JSON reader's words>"
    m = ID.match(v) if isinstance(v, str) else None
    return m.group(1) + "_<id>" if m else v


def body_of(text, kind):
    if "event-stream" in kind:
        out = []
        for ev in text.split("\n\n"):
            ls = ev.strip().splitlines()
            data = [l[6:] for l in ls if l.startswith("data: ")]
            if not data:
                continue                              # comments: keep-alive
            name = [l[7:] for l in ls if l.startswith("event: ")]
            out.append([*name, blank(json.loads(data[0])) if data[0] != "[DONE]" else "[DONE]"])
        return out
    try:
        return blank(json.loads(text))
    except ValueError:
        return text


def send(port, path, body, headers):
    data = None if body is None else body.encode() if isinstance(body, str) else json.dumps(body).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json", **headers})
    try:
        resp = urllib.request.urlopen(r, timeout=60)
    except urllib.error.HTTPError as e:
        resp = e
    text = resp.read().decode()
    return resp.status if hasattr(resp, "status") else resp.code, body_of(text, resp.headers.get("Content-Type", ""))


def gens(who):
    return [(l.split()[0], l.split()[1], l.split()[-1]) for l in open(logs[who]) if l.startswith("GEN")]


def first_difference(x, y, at=""):
    if type(x) is type(y) and isinstance(x, dict):
        for k in [*x, *[k for k in y if k not in x]]:
            if k not in x or k not in y:
                return f"{at}/{k}: only in {'rust' if k not in x else 'python'}: {json.dumps(y.get(k, x.get(k)), ensure_ascii=False)[:300]}"
            if x[k] != y[k]:
                return first_difference(x[k], y[k], f"{at}/{k}")
    if type(x) is type(y) and isinstance(x, list):
        for i, (p, q) in enumerate(zip(x, y)):
            if p != q:
                return first_difference(p, q, f"{at}/{i}")
        return f"{at}: {len(x)} (python) and {len(y)} (rust) items; next: {json.dumps((x[len(y):] or y[len(x):])[0], ensure_ascii=False)[:300]}"
    return f"{at}: python {json.dumps(x, ensure_ascii=False)[:400]}\n{' ' * 12}rust   {json.dumps(y, ensure_ascii=False)[:400]}"


bad, rows = 0, []
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.rs_port}/health", timeout=1); break
        except Exception:
            time.sleep(0.2)
    for (name, path, body, want, *more), stream in runs:
        headers = more[0] if more else {}
        if stream:
            body = {**body, "stream": True}
        res, sent = {}, {}
        for who, port in (("python", a.py_port), ("rust", a.rs_port)):
            before = len(gens(who))
            res[who] = send(port, path, body, headers)
            time.sleep(0.1)                           # the engine's record is written as it reads the line
            sent[who] = gens(who)[before:]
        same = res["python"] == res["rust"] and sent["python"] == sent["rust"]
        bad += not same
        rows.append({"case": name, "stream": stream, "same": same, "status": res["python"][0], "passes": len(sent["python"]), **({} if same else {"python": res["python"], "rust": res["rust"]})})
        print(("ok   " if same else "DIFF ") + f"{name:44s} {'stream' if stream else '':6s} {res['python'][0]} passes={len(sent['python'])}")
        if res["python"] != res["rust"]:
            print("     reply " + first_difference(list(res["python"]), list(res["rust"])))
        if sent["python"] != sent["rust"]:
            print("     engine " + "; ".join(f"{w}: {[(g[0], g[1], len(g[2].split(','))) for g in sent[w]]}" for w in sent))
        for who in sent:
            if len(sent[who]) != len(want):
                raise SystemExit(f"DESYNC: {who} made {len(sent[who])} engine passes, the case expects {len(want)}: the cases after it would get the wrong script")
finally:
    rs.terminate()
    subprocess.run([HERE + "/mock_server.sh", "stop", a.work + "/py"], env={**os.environ, "STRATA_PROD": a.prod}, capture_output=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"set": a.set, "compared": len(rows), "different": bad, "expected": len(runs), "results": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(rows) - bad} of {len(rows)} equal ({len(runs)} planned)")
sys.exit(1 if bad or len(rows) != len(runs) else 0)
