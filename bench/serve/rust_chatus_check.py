#!/usr/bin/env python3
"""G2c (what chatus reads): the shapes of the replies and the small routes, Rust server against the Python server on the mock engine.

SSE chunk structure (which chunk carries role / finish / usage / timings / prompt_progress), the keys of `timings`, the GEN lines the engine got
(`ckpt=0` for `strata_checkpoint: false`), /props, /v1/models, /health. Values that are clocks are not compared. No GPU.
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--prod", default="/nvme/stratarustus-prod")
ap.add_argument("--rust", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--py-port", type=int, default=8099)
ap.add_argument("--rs-port", type=int, default=8098)
ap.add_argument("--corpus", help="parser_oracle.py dump: also send N of its specimens (the retries of the Python server that would send a second request are off)")
ap.add_argument("--corpus-n", type=int, default=150)
ap.add_argument("--corpus-seed", type=int, default=5)
ap.add_argument("--corpus-only", action="store_true", help="only the corpus cases")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.work, exist_ok=True)

sys.path.insert(0, a.prod + "/terminal"); sys.path.insert(0, a.prod + "/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402
d = a.prod + "/pack/tokenizer"
vocab = json.load(open(d + "/vocab.json"))
tok = Tokenizer(sorted(vocab, key=vocab.get), open(d + "/merges.txt").read().splitlines(), json.load(open(d + "/token_type.json")), pre="qwen4")
enc = lambda t: tok.encode(t, parse_special=True)

END = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "sh", "description": "run", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}, "timeout": {"type": "integer"}, "ratio": {"type": "number"}, "verbose": {"type": "boolean"}, "flags": {"type": "array", "items": {"type": "string"}},
    "opts": {"type": "object"}, "any": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}}]
U = lambda c: {"role": "user", "content": c}
call = lambda name, body: f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
param = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"

END = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "sh", "description": "run", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}, "timeout": {"type": "integer"}, "ratio": {"type": "number"}, "verbose": {"type": "boolean"}, "flags": {"type": "array", "items": {"type": "string"}},
    "opts": {"type": "object"}, "any": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}}]
U = lambda c: {"role": "user", "content": c}
call = lambda name, body: f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
param = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"


W = lambda n: "w" + " w" * (n - 1)                    # n tokens of plain reasoning text
END = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "sh", "description": "run", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}, "timeout": {"type": "integer"}, "ratio": {"type": "number"}, "verbose": {"type": "boolean"}, "flags": {"type": "array", "items": {"type": "string"}},
    "opts": {"type": "object"}, "any": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}}]
U = lambda c: {"role": "user", "content": c}
call = lambda name, body: f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
param = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"

END = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "sh", "description": "run", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}, "timeout": {"type": "integer"}, "ratio": {"type": "number"}, "verbose": {"type": "boolean"}, "flags": {"type": "array", "items": {"type": "string"}},
    "opts": {"type": "object"}, "any": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}}}}},
    {"type": "function", "function": {"name": "noargs", "parameters": {"type": "object", "properties": {}}}}]
U = lambda c: {"role": "user", "content": c}
call = lambda name, body: f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
param = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"


W = lambda n: "w" + " w" * (n - 1)                    # n tokens of plain reasoning text

big = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma " * 330       # a prompt of a few thousand tokens: the mock reads it in chunks
cases = [
    ("stream-usage-progress", {"stream": True, "stream_options": {"include_usage": True}, "return_progress": True}, "Hello there, friend." + END, False),
    ("stream-usage-progress-big", {"stream": True, "stream_options": {"include_usage": True}, "return_progress": True, "_big": True}, "Hello there, friend." + END, False),
    ("stream-no-usage-option", {"stream": True}, "Hello there, friend." + END, False),
    ("stream-progress-without-stream-flag-json", {"return_progress": True}, "Hello there, friend." + END, False),
    ("stream-think-answer", {"stream": True, "stream_options": {"include_usage": True}}, "Let me think.</think>\n\nThe answer is 42." + END, True),
    ("stream-tool", {"stream": True, "stream_options": {"include_usage": True}, "tools": TOOLS}, "</think>\n\n" + call("sh", param("cmd", "ls")) + END, True),
    ("json-plain", {}, "Hello there, friend." + END, False),
    ("json-think", {}, "Let me think.</think>\n\nThe answer is 42." + END, True),
    ("checkpoint-false-stream", {"stream": True, "strata_checkpoint": False}, "ok" + END, False),
    ("checkpoint-false-json", {"strata_checkpoint": False}, "ok" + END, False),
    ("checkpoint-true", {"strata_checkpoint": True}, "ok" + END, False),
    ("progress-false", {"stream": True, "return_progress": False}, "ok" + END, False),
]
# the context-fit rules (Python `Service.prepare`): no limit asked for, a limit over the room, a room under what an answer needs, no room.
# `_room` = the room the prompt leaves, in tokens (the prompt is `x x x ...`, sized from two probes of the Python server)
for room in (5000, 1500, 900, 3, -50):
    cases.append((f"fit-room-{room}-max-20000", {"_room": room, "max_tokens": 20000}, "ok" + END, False))
    cases.append((f"fit-room-{room}-no-max", {"_room": room, "_nomax": True}, "ok" + END, False))
cases.append(("fit-short-no-max", {"_nomax": True}, "ok" + END, False))
cases.append(("fit-short-huge-max", {"max_tokens": 10_000_000}, "ok" + END, False))
cases.append(("fit-max-completion-tokens", {"max_completion_tokens": 33, "_nomax": True}, "ok" + END, False))
cases.append(("fit-max-tokens-zero", {"max_tokens": 0}, "ok" + END, False))
cases.append(("fit-max-tokens-minus-one", {"max_tokens": -1}, "ok" + END, False))
cases.append(("fit-max-tokens-minus-two", {"max_tokens": -2}, "ok" + END, False))
for label, extra in (("string", {"max_tokens": "17"}), ("signed-string", {"max_tokens": "+5"}), ("whole-float", {"max_tokens": 6.0}), ("fraction", {"max_tokens": 2.5}),
                     ("bool", {"max_tokens": True}), ("words", {"max_tokens": "many"}), ("null", {"max_tokens": None}), ("list", {"max_tokens": [3]}),
                     ("completion-wins", {"max_tokens": 50, "max_completion_tokens": 7}), ("completion-zero-falls-back", {"max_tokens": 9, "max_completion_tokens": 0}),
                     ("completion-minus-one-wins", {"max_tokens": 9, "max_completion_tokens": -1}), ("completion-bad", {"max_tokens": 9, "max_completion_tokens": "x"}),
                     ("old-bad-new-fine", {"max_tokens": -9, "max_completion_tokens": 4})):
    cases.append((f"limit-{label}", extra, "ok" + END, False))
script_path = os.path.join(a.work, "script.json")
json.dump([enc(t) for _, _, t, _ in cases for _ in (0,)], open(script_path, "w"))
CTX = 147456
env = {**os.environ, "MOCK_SCRIPT": script_path}
subprocess.run([HERE + "/mock_server.sh", "start", a.work + "/py", str(a.py_port)], env=env, check=True, capture_output=True)
os.makedirs(a.work + "/rs", exist_ok=True)
rs_gens = a.work + "/rs/gens.log"
open(rs_gens, "w").close()
rs_env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": d, "Q4S_MOCK_END_IDS": "248046,248044", "Q4S_MOCK_SCRIPT": script_path, "Q4S_MOCK_RECORD": rs_gens}
rs = subprocess.Popen([a.rust, f"127.0.0.1:{a.rs_port}", "qwen4-35b-a3b-mock", "--", "python3", a.prod + "/terminal/tools/q4s_mock_engine.py", "--serve", "--max-ctx", "147456"],
                      env=rs_env, stdout=subprocess.DEVNULL, stderr=open(a.work + "/rust.log", "w"))
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.rs_port}/health", timeout=1); break
        except Exception:
            time.sleep(0.2)

    def call_http(port, method, path, body, key):
        h = {"Content-Type": "application/json"}
        if key: h["Authorization"] = "Bearer test-only-key"
        r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode() if body is not None else None, h, method=method)
        try:
            resp = urllib.request.urlopen(r, timeout=120)
            return resp.status, resp.read().decode(), resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers.get("Content-Type", "")

    def gens(path):
        out = []
        for l in open(path):
            if l.startswith("GEN"):
                p = l.split()
                out.append((int(p[1]), [x for x in p[2:-1] if x.startswith("ckpt=")], len(p[-1].split(","))))
        return out

    CLOCKS = {"prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_ms", "predicted_per_token_ms", "predicted_per_second", "time_ms"}

    def shape(j):
        """a chunk without its ids and clocks: which fields it has, and the values that are not clocks"""
        out = {k: ("<%s>" % type(v).__name__) for k, v in j.items() if k not in ("id", "created", "usage", "timings", "prompt_progress", "choices", "model")}
        out["choices"] = [{"delta": sorted((c.get("delta") or {}).keys()), "finish": c.get("finish_reason")} for c in j.get("choices", [])]
        if "usage" in j: out["usage"] = {k: v for k, v in (j["usage"] or {}).items() if k != "prompt_tokens_details"} if j["usage"] else j["usage"]
        if "usage" in j and j["usage"]: out["usage_cached"] = (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") is not None
        if "timings" in j: out["timings"] = {k: (None if k in CLOCKS else v) for k, v in j["timings"].items()}
        if "prompt_progress" in j: out["prompt_progress"] = {k: (None if k in CLOCKS else v) for k, v in j["prompt_progress"].items()}
        return out

    def summarise(code, text, ctype, stream):
        if code != 200:
            return (code, ((json.loads(text).get("error") or {}).get("message")))
        if not stream:
            j = json.loads(text)
            return (code, {"shape": shape(j), "message_keys": sorted(j["choices"][0]["message"].keys())})
        chunks, comments = [], 0
        for line in text.splitlines():
            if line.startswith(":"): comments += 1
            elif line.startswith("data: ") and line != "data: [DONE]": chunks.append(shape(json.loads(line[6:])))
        # the progress chunks repeat while the prompt is read: how many is up to the engine's pacing; their fields are compared once
        dedup = []
        for c in chunks:
            if dedup and "prompt_progress" in c and "prompt_progress" in dedup[-1]: continue
            dedup.append(c)
        return (code, {"chunks": dedup, "done": "data: [DONE]" in text, "ctype": ctype.split(";")[0]})

    rows, bad = [], 0
    calibrated = None
    for (name, extra, text, think), want in zip(cases, [None] * len(cases)):
        if "_room" in extra and not calibrated:
            probes = {}
            for words in (1000, 5000):
                for port in (a.py_port, a.rs_port):          # both engines see the same history, so their prefix caches agree
                    code, out, _ = call_http(port, "POST", "/v1/chat/completions", {"model": "x", "messages": [U("x " * words)], "max_tokens": 4, "reasoning_effort": "off"}, port == a.rs_port)
                    if port == a.py_port:
                        probes[words] = json.loads(out)["usage"]["prompt_tokens"]
                    else:
                        print(f"probe {words} words: python {probes[words]} tokens; rust status {code}: {out[:200]}")
            per_word = (probes[5000] - probes[1000]) / 4000
            offset = probes[1000] - per_word * 1000
            calibrated = (per_word, offset)
        text_for = lambda room: "x " * max(1, round((CTX - 8 - room - calibrated[1]) / calibrated[0]))  # noqa: E731
        body = {"model": "x", "messages": [U(text_for(extra["_room"]) if "_room" in extra else ("go" if not extra.get("_big") else big))],
                **({} if extra.get("_nomax") else {"max_tokens": 4000}), **{k: v for k, v in extra.items() if k not in ("_big", "_room", "_nomax")}}
        if not think: body["reasoning_effort"] = "off"
        res, sent = {}, {}
        for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
            log = a.work + "/py/gens.log" if who == "python" else rs_gens
            before = len(gens(log))
            code, out, ctype = call_http(port, "POST", "/v1/chat/completions", body, key)
            time.sleep(0.15)
            sent[who] = gens(log)[before:]
            try:
                res[who] = summarise(code, out, ctype, bool(body.get("stream")))
            except Exception as e:
                res[who] = (code, f"unparseable: {e}: {out[:200]}")
        # the prompt length is the same on both sides; the limit and the ckpt key are what is checked
        if name.startswith("checkpoint-false"):
            res = {w: "engine line only" for w in res}
        same = res["python"] == res["rust"] and [(m, k) for m, k, _ in sent["python"]] == [(m, k) for m, k, _ in sent["rust"]]
        bad += not same
        rows.append({"case": name, "same": same, "python": res["python"], "rust": res["rust"], "gens_python": sent["python"], "gens_rust": sent["rust"]})
        print(("ok   " if same else "DIFF ") + name + ("" if same else f"\n       python {json.dumps(res['python'])[:900]}\n       rust   {json.dumps(res['rust'])[:900]}\n       engine python {sent['python']} rust {sent['rust']}"))

    # the small routes
    def route(method, path, body=None, norm=lambda j: j):
        global bad
        res = {}
        for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
            code, out, ctype = call_http(port, method, path, body, key)
            try:
                j = json.loads(out)
                res[who] = (code, (j.get("error") or {}).get("message") if code != 200 else norm(j))
            except Exception:
                res[who] = (code, out[:200])
        same = res["python"] == res["rust"]
        bad += not same
        rows.append({"case": f"{method} {path}", "same": same, "python": res["python"], "rust": res["rust"]})
        print(("ok   " if same else "DIFF ") + f"{method} {path}" + ("" if same else f"\n       python {json.dumps(res['python'])[:700]}\n       rust   {json.dumps(res['rust'])[:700]}"))
    def drop(*keys, **fixed):
        def f(j):
            if isinstance(j, dict):
                j = {k: v for k, v in j.items() if k not in keys}
                for k, v in fixed.items():
                    if k in j: j[k] = v
            return j
        return f
    def props(j):
        j = drop("model_path", "build_info", "chat_template", "reasoning_efforts", "thinking_off")(j)
        return j
    route("GET", "/props", norm=props)
    route("GET", "/props?model=nope")
    route("GET", "/v1/models", norm=lambda j: {**j, "data": [{k: ("<t>" if k == "created" else v) for k, v in m.items() if k not in ("id", "reasoning_efforts", "thinking_off")} for m in j.get("data", [])]})
    route("GET", "/health", norm=lambda j: {k: v for k, v in j.items() if k not in ("model", "api_key") and not k.startswith("seamless")})
    route("GET", "/no/such/route")
    # /metrics: the same keys, and the same counts after the same requests (times and rates differ)
    def metrics_shape(j):
        r0 = (j.get("requests") or [{}])[0]
        return {"top": sorted(j), "live": sorted(j.get("live", {})), "totals": sorted(j.get("totals", {})), "request": sorted(r0),
                "counts": {k: j["totals"].get(k) for k in ("requests", "prompt_tokens", "reused", "output_tokens", "drafts_offered", "drafts_accepted")},
                "last": {k: r0.get(k) for k in ("prompt_tokens", "reused", "output_tokens", "finish", "prompt_total")},
                "state": j["live"].get("state"), "queued": j["live"].get("queued"), "kept": j.get("requests_kept"),
                "engine": {k: j["engine"].get(k) for k in ("max_context", "images")}}
    mj, hist = {}, {}
    for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
        full = json.loads(call_http(port, "GET", "/metrics?requests=all", None, key)[1])
        hist[who] = [(r.get("finish"), r.get("prompt_tokens"), r.get("output_tokens")) for r in reversed(full["requests"])]
        mj[who] = metrics_shape(json.loads(call_http(port, "GET", "/metrics", None, key)[1]))
    if mj["python"]["counts"] != mj["rust"]["counts"]:
        import difflib
        print("   requests kept (oldest first), python vs rust:")
        for l in difflib.unified_diff([str(x) for x in hist["python"]], [str(x) for x in hist["rust"]], "python", "rust", lineterm="", n=1):
            print("     " + l)
    # the Python server's /metrics has hardware telemetry and a few facts of its own that this server has no source for
    only_python = {"top": ["conversation_cache"] if False else [], }
    shape_same = {k: (mj["python"][k] == mj["rust"][k]) for k in mj["python"]}
    for k in ("top", "live", "request", "totals", "engine"):
        pass
    for k, same in shape_same.items():
        if not same:
            print(f"   /metrics {k}: python {json.dumps(mj['python'][k])[:300]}\n                  rust   {json.dumps(mj['rust'][k])[:300]}")
    same = all(shape_same.values()); bad += not same
    rows.append({"case": "GET /metrics", "same": same, "python": mj["python"], "rust": mj["rust"]})
    print(("ok   " if same else "DIFF ") + "GET /metrics (keys, counts, last request)")
    prom = {}
    for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
        for path, hdr in (("/metrics/prometheus", None), ("/metrics", "text/plain")):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={**({"Authorization": "Bearer test-only-key"} if key else {}), **({"Accept": hdr} if hdr else {})})
            body = urllib.request.urlopen(r, timeout=30).read().decode()
            prom[(who, path)] = {l.split("{")[0].split(" ")[0] for l in body.splitlines() if l and not l.startswith("#")}
    for path in ("/metrics/prometheus", "/metrics"):
        py, rset = prom[("python", path)], prom[("rust", path)]
        # the mock engine's own decode clock reads 0 or 0.1 ms by the load on the host: the gauge exists only when it is non-zero
        py, rset = py - {"strata:last_decode_tok_s"}, rset - {"strata:last_decode_tok_s"}
        # the names vLLM / llama.cpp dashboards use must all be there; what Python adds from its hardware telemetry is not expected here
        missing = sorted(n for n in py - rset if not n.startswith("strata:gpu") and not n.startswith("strata:cpu") and not n.startswith("strata:ram") and not n.startswith("strata:conversation") and not n.startswith("strata:tool_") and not n.startswith("strata:last_hit"))
        extra = sorted(rset - py)
        same = not missing and not extra; bad += not same
        rows.append({"case": f"GET {path} (Prometheus names)", "same": same, "missing_in_rust": missing, "extra_in_rust": extra})
        print(("ok   " if same else "DIFF ") + f"GET {path} (Prometheus names)" + ("" if same else f" missing {missing} extra {extra}"))
    # the template itself, byte for byte
    tpl = {}
    for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
        tpl[who] = json.loads(call_http(port, "GET", "/props", None, key)[1]).get("chat_template")
    same = tpl["python"] == tpl["rust"]; bad += not same
    rows.append({"case": "GET /props chat_template", "same": same, "lengths": {w: len(t or "") for w, t in tpl.items()}})
    print(("ok   " if same else "DIFF ") + "GET /props chat_template" + ("" if same else f" {({w: len(t or '') for w, t in tpl.items()})}"))
    if not same and tpl["python"] and tpl["rust"]:
        i = next((k for k, (x, y) in enumerate(zip(tpl["python"], tpl["rust"])) if x != y), min(len(tpl["python"]), len(tpl["rust"])))
        print("       first difference at", i, repr(tpl["python"][i - 20:i + 40]), repr(tpl["rust"][i - 20:i + 40]))
    json.dump({"cases": len(rows), "different": bad, "results": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(rows) - bad}/{len(rows)} equal")
finally:
    rs.terminate()
    subprocess.run([HERE + "/mock_server.sh", "stop", a.work + "/py"], capture_output=True)
sys.exit(1 if bad else 0)
