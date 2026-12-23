#!/usr/bin/env python3
"""G2b (replies of several engine passes): the thinking closed at its budget, a forced call opened after the thinking, a repeated token.

Same set-up as rust_reply_check.py, but a case is a list of scripts, one per engine pass the server is expected to make. Besides the reply, what
each server sent the engine is compared: the limit and the prompt ids of every pass (the second pass's prompt is the first's plus what the model
wrote plus what the server wrote between them). The mock engine is the G2 one. No GPU.

G2 (output side), the original text: given the same engine replies, do the Rust server and the Python server answer the client the same way?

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
ap.add_argument("--only", help="comma-separated parts of case names")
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
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split()
V = lambda n: enc(" ".join(WORDS[(i * 7) % len(WORDS)] + str(i % 10) for i in range(n)))[:n]       # n tokens of reasoning with no long run of one token
repeat_ids = enc(" a") * 300
FORCE_SH = {"type": "function", "function": {"name": "sh"}}
rest_of_call = param("cmd", "ls") + "</function>\n</tool_call>" + END
# (name, [script text or id list per pass], request extras)
cases = [
    ("budget-wrap", [W(40), "The answer is 42." + END], {"reasoning_budget_tokens": 8}),
    ("budget-alias-thinking_budget_tokens", [W(40), "Fine." + END], {"thinking_budget_tokens": 8}),
    ("budget-alias-null-first", [W(40), "Fine." + END], {"reasoning_budget_tokens": None, "thinking_budget": 8}),
    ("budget-not-reached", ["short thought</think>\n\nOK." + END], {"reasoning_budget_tokens": 100}),
    ("budget-zero-is-none", ["short thought</think>\n\nOK." + END], {"reasoning_budget_tokens": 0}),
    ("budget-off-thinking-ignored", ["plain answer" + END], {"reasoning_effort": "off", "reasoning_budget_tokens": 3}),
    ("budget-wrap-tool-call", [W(30), call("sh", param("cmd", "ls")) + END], {"reasoning_budget_tokens": 6, "tools": TOOLS}),
    ("answer-room-wrap", [V(700), "Done." + END], {"max_tokens": 1100}),
    ("answer-room-below-1024", [V(1200)], {"max_tokens": 1000}),
    ("budget-capped-by-room", [V(300), "Done." + END], {"max_tokens": 600, "reasoning_budget_tokens": 5000}),
    ("budget-no-room-for-wrap", [W(40)], {"max_tokens": 20, "reasoning_budget_tokens": 18}),
    ("forced-named-after-thinking", ["Let me think.\n</think>\n\n", rest_of_call], {"tools": TOOLS, "tool_choice": FORCE_SH}),
    ("forced-required-two-tools", ["Hmm.\n</think>\n\n", "<function=sh>\n" + rest_of_call], {"tools": TOOLS, "tool_choice": "required"}),
    ("forced-after-think-then-stop", ["reasoning only</think>" + END, rest_of_call], {"tools": TOOLS, "tool_choice": FORCE_SH}),
    ("forced-no-think-close-then-stop", ["reasoning and nothing else" + END], {"tools": TOOLS, "tool_choice": FORCE_SH}),
    ("forced-with-budget-wrap", [W(30), rest_of_call], {"tools": TOOLS, "tool_choice": FORCE_SH, "reasoning_budget_tokens": 5}),
    ("forced-thinking-off", [rest_of_call], {"tools": TOOLS, "tool_choice": FORCE_SH, "reasoning_effort": "off"}),
    ("repeated-token", [repeat_ids], {}),
    ("repeated-token-answer", [enc("fine</think>\n\n") + enc(" b") * 300], {}),
    ("budget-bad-string", [], {"reasoning_budget_tokens": "abc"}),
    ("budget-bad-float", [], {"thinking_budget": 2.5}),
    ("budget-bad-bool", [], {"reasoning_budget_tokens": True}),
    ("budget-float-whole", [W(40), "Ok." + END], {"reasoning_budget_tokens": 8.0}),
    ("budget-negative", ["short</think>\n\nOK." + END], {"reasoning_budget_tokens": -4}),
]
if a.only:
    cases = [c for c in cases if any(x in c[0] for x in a.only.split(","))]
to_ids = lambda x: x if isinstance(x, list) else enc(x)
passes = [[to_ids(p) for p in ps] for _, ps, _ in cases]
script_path = os.path.join(a.work, "script.json")
# each case runs twice (JSON and stream) on each server: its passes are handed out twice in turn
json.dump([p for ps in passes for _ in (0, 1) for p in ps], open(script_path, "w"))

env = {**os.environ, "MOCK_SCRIPT": script_path}
subprocess.run([HERE + "/mock_server.sh", "start", a.work + "/py", str(a.py_port)], env=env, check=True, capture_output=True)
os.makedirs(a.work + "/rs", exist_ok=True)
rs_gens = a.work + "/rs/gens.log"
open(rs_gens, "w").close()
rs_env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": d, "Q4S_MOCK_END_IDS": "248046,248044", "Q4S_MOCK_SCRIPT": script_path,
          "Q4S_MOCK_RECORD": rs_gens}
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
                "prompt_tokens": j["usage"]["prompt_tokens"], "completion_tokens": j["usage"]["completion_tokens"],
                "cached": (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"), "reasoning_tokens": (j["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")}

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
                "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
                "cached": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"), "reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")}

    def gens(path):
        """(max_new, prompt ids) of every GEN line the engine got"""
        out = []
        for l in open(path):
            if l.startswith("GEN"):
                p = l.split()
                out.append((int(p[1]), [int(x) for x in p[-1].split(",")]))
        return out

    def brief(g):
        """the prompt ids as (length, a hash of them, the last 12 ids): enough to tell where two prompts differ"""
        import hashlib
        return [(m, len(i), hashlib.sha1(",".join(map(str, i)).encode()).hexdigest()[:10], i[-12:]) for m, i in g]

    bad, rows = 0, []
    for (name, _, extra), want in zip(cases, passes):
        for stream in (False, True):
            body = {"model": "x", "messages": [U("go")], "max_tokens": 4000, **extra}
            if stream:
                body["stream"] = True; body["stream_options"] = {"include_usage": True}
            res, sent = {}, {}
            for who, port, key in (("python", a.py_port, False), ("rust", a.rs_port, True)):
                log = a.work + "/py/gens.log" if who == "python" else rs_gens
                before = len(gens(log))
                code, text_out = post(port, body, key)
                time.sleep(0.15)               # the engine's record is written as it reads the line
                sent[who] = gens(log)[before:]
                if len(sent[who]) != len(want) and code == 200:
                    print(f"DESYNC: the {who} server made {len(sent[who])} engine passes for case {name} (expected {len(want)}); the cases after it would get the wrong script")
                    rows.append({"case": name, "stream": stream, "desync": who, "sent": brief(sent[who])})
                    json.dump({"desync": name, "results": rows}, open(a.out, "w"), indent=1, ensure_ascii=False); sys.exit(2)
                try:
                    res[who] = (code, (summarise_sse if stream else summarise_json)(text_out) if code == 200 else loads_or_raw(text_out))
                except Exception as e:
                    res[who] = (code, f"unparseable: {e}: {text_out[:200]}")
            same_reply = res["python"] == res["rust"]
            same_gens = sent["python"] == sent["rust"]
            same = same_reply and same_gens
            bad += not same
            rows.append({"case": name, "stream": stream, "same": same, "same_reply": same_reply, "same_engine_lines": same_gens,
                         "python": res["python"], "rust": res["rust"], "gens_python": brief(sent["python"]), "gens_rust": brief(sent["rust"])})
            print(("ok   " if same else "DIFF ") + f"{name:36s} {'stream' if stream else 'json  '} passes={len(sent['python'])}"
                  + ("" if same else f"\n       python {res['python']}\n       rust   {res['rust']}"
                     + ("" if same_gens else f"\n       python engine {brief(sent['python'])}\n       rust   engine {brief(sent['rust'])}")))
    json.dump({"cases": len(rows), "different": bad, "results": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(rows) - bad}/{len(rows)} equal")
finally:
    rs.terminate()
    subprocess.run([HERE + "/mock_server.sh", "stop", a.work + "/py"], capture_output=True)
sys.exit(1 if bad else 0)
