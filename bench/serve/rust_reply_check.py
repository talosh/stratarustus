#!/usr/bin/env python3
"""G2 (output side): given the same engine replies, do the Rust server and the Python server answer the client the same way?

The engine is upstream's mock (`q4s_mock_engine.py`) replaying a script of token ids per request, behind both servers. Each case is sent
to both, one at a time and in the same order (the mock hands out its scripts in turn), once as JSON and once as an SSE stream. Compared:
content, reasoning, tool calls (name + arguments; the call ids are random), finish_reason, usage. Needs no GPU.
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

# (name, script text, request extras)
cases = [
    ("plain-off", "Hello there, friend." + END, {"reasoning_effort": "off"}),
    ("think-then-answer", "Let me think.\nStep one.</think>\n\nThe answer is 42." + END, {}),
    ("think-no-close-length", "still thinking and thinking and thinking", {"max_tokens": 6}),
    ("answer-length", "one two three four five six seven eight", {"reasoning_effort": "off", "max_tokens": 5}),
    ("empty-reply", END, {"reasoning_effort": "off"}),
    ("think-only", "reasoning only</think>" + END, {}),
    ("tool-one", "</think>\n\n" + call("sh", param("cmd", "ls -la")) + END, {"tools": TOOLS}),
    ("tool-with-text", "I will look.\n</think>\n\nChecking now.\n\n" + call("sh", param("cmd", "pwd")) + END, {"tools": TOOLS}),
    ("tool-two", "</think>\n\n" + call("sh", param("cmd", "a")) + "\n" + call("noargs", "") + END, {"tools": TOOLS}),
    ("tool-typed", "</think>\n\n" + call("sh", param("cmd", "x") + param("timeout", "30") + param("ratio", "0.5") + param("verbose", "true") + param("flags", '["-a", "-b"]') + param("opts", '{"k": 1}') + param("any", "false")) + END, {"tools": TOOLS}),
    ("tool-bad-int", "</think>\n\n" + call("sh", param("cmd", "x") + param("timeout", "soon")) + END, {"tools": TOOLS}),
    ("tool-unknown-fn", "</think>\n\n" + call("nope", param("a", "1")) + END, {"tools": TOOLS}),
    ("tool-unclosed", "</think>\n\n<tool_call>\n<function=sh>\n<parameter=cmd>\nls", {"tools": TOOLS, "max_tokens": 40}),
    ("tool-multiline-param", "</think>\n\n" + call("sh", param("cmd", "echo a\necho b\n  indented")) + END, {"tools": TOOLS}),
    ("tool-off-thinking", call("sh", param("cmd", "ls")) + END, {"tools": TOOLS, "reasoning_effort": "off"}),
    ("tool-tags-in-text-no-tools", "use <tool_call> tags like this" + END, {"reasoning_effort": "off"}),
    ("stop-string", "alpha beta STOP gamma delta" + END, {"reasoning_effort": "off", "stop": ["STOP"]}),
    ("stop-two", "one\n\ntwo END three" + END, {"reasoning_effort": "off", "stop": ["\n\n", "END"]}),
    ("unicode", "Zürich — 東京 😀 naïve" + END, {"reasoning_effort": "off"}),
    ("think-unicode", "考えている…</think>\n\n答え: 四十二 🙂" + END, {}),
    ("think-in-answer-off", "<think>inner</think>visible" + END, {"reasoning_effort": "off"}),
    ("long-answer", " ".join(f"word{i}" for i in range(200)) + END, {"reasoning_effort": "off"}),
]
if a.corpus:
    import random
    rows = [json.loads(l) for l in open(a.corpus)]
    rng = random.Random(a.corpus_seed)
    rng.shuffle(rows)
    picked = []
    for r in rows:
        if r["thinking"] and "</think>" not in r["text"]:
            continue                 # the Python server would close the thinking and ask again: a second request the script has no answer for
        if len(picked) >= a.corpus_n:
            break
        tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters") or {"type": "object", "properties": {}}}} for t in r["tools"]]
        extra = {"tools": tools} if tools else {}
        if not r["thinking"]:
            extra["reasoning_effort"] = "off"
        picked.append(("c:" + r["name"][:40], r["text"] + (END if r["finish"] == "stop" else ""), extra))
    cases = picked if a.corpus_only else cases + picked
ids = [enc(t) for _, t, _ in cases]
script_path = os.path.join(a.work, "script.json")
# each case runs twice (JSON and stream) on each server: the same script is handed out twice in turn
json.dump([x for x in ids for _ in (0, 1)], open(script_path, "w"))

env = {**os.environ, "MOCK_SCRIPT": script_path}
subprocess.run([HERE + "/mock_server.sh", "start", a.work + "/py", str(a.py_port)] + (["STRATA_TOOL_MARKUP_RETRY=0"] if a.corpus else []), env=env, check=True, capture_output=True)
rs_env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": d, "Q4S_MOCK_END_IDS": "248046,248044", "Q4S_MOCK_SCRIPT": script_path}
rs = subprocess.Popen([a.rust, f"127.0.0.1:{a.rs_port}", "mock", "--", "python3", a.prod + "/terminal/tools/q4s_mock_engine.py", "--serve", "--max-ctx", "147456"],
                      env=rs_env, stdout=subprocess.DEVNULL, stderr=open(a.work + "/rust.log", "w"))
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.rs_port}/health", timeout=1); break
        except Exception:
            time.sleep(0.2)

    def post(port, body, key):
        h = {"Content-Type": "application/json"}
        if key: h["Authorization"] = "Bearer test-only-key"
        r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), h)
        try:
            resp = urllib.request.urlopen(r, timeout=120)
            return resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def summarise_json(body):
        j = json.loads(body); c = j["choices"][0]; m = c["message"]
        calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in m.get("tool_calls") or []]
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "", "calls": calls, "finish": c["finish_reason"],
                "prompt_tokens": j["usage"]["prompt_tokens"], "completion_tokens": j["usage"]["completion_tokens"]}

    def loads_or_raw(t):
        try:
            return json.loads(t) if t else None
        except ValueError:
            return "raw:" + t

    def summarise_sse(body):
        content, reasoning, calls, finish, usage = "", "", {}, None, None
        for line in body.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                content += dl.get("content") or ""
                reasoning += dl.get("reasoning_content") or dl.get("reasoning") or ""
                for t in dl.get("tool_calls") or []:
                    e = calls.setdefault(t["index"], {"name": "", "args": ""})
                    e["name"] += (t.get("function") or {}).get("name") or ""
                    e["args"] += (t.get("function") or {}).get("arguments") or ""
                finish = c.get("finish_reason") or finish
        return {"content": content, "reasoning": reasoning, "calls": [(c["name"], loads_or_raw(c["args"])) for _, c in sorted(calls.items())], "finish": finish,
                "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens")}

    bad, rows = 0, []
    for (name, text, extra) in cases:
        for stream in (False, True):
            body = {"model": "x", "messages": [U("go")], "max_tokens": 4000, **extra}
            if stream:
                body["stream"] = True; body["stream_options"] = {"include_usage": True}
            res = {}
            for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
                gens_before = sum(1 for l in open(a.work + "/py/gens.log") if l.startswith("GEN")) if who == "python" else 0
                code, text_out = post(port, body, key)
                if who == "python":
                    made = sum(1 for l in open(a.work + "/py/gens.log") if l.startswith("GEN")) - gens_before
                    if made != 1:
                        print(f"DESYNC: the Python server sent {made} requests to the engine for case {name}; the cases after it would get the wrong script")
                        json.dump({"desync": name}, open(a.out, "w")); sys.exit(2)
                try:
                    res[who] = (code, (summarise_sse if stream else summarise_json)(text_out) if code == 200 else text_out[:200])
                except Exception as e:
                    res[who] = (code, f"unparseable: {e}: {text_out[:200]}")
            same = res["python"] == res["rust"]
            bad += not same
            rows.append({"case": name, "stream": stream, "same": same, "python": res["python"], "rust": res["rust"]})
            print(("ok   " if same else "DIFF ") + f"{name:26s} {'stream' if stream else 'json  '}" + ("" if same else f"\n       python {res['python']}\n       rust   {res['rust']}"))
    json.dump({"cases": len(rows), "different": bad, "results": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(rows) - bad}/{len(rows)} equal")
finally:
    rs.terminate()
    subprocess.run([HERE + "/mock_server.sh", "stop", a.work + "/py"], capture_output=True)
sys.exit(1 if bad else 0)
