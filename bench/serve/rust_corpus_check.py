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
rng = random.Random(11)


def U(c): return {"role": "user", "content": c}
def S(c): return {"role": "system", "content": c}
def A(c, **k): return {"role": "assistant", "content": c, **k}
def T(i, c): return {"role": "tool", "tool_call_id": i, "content": c}
def call(i, name, args): return {"id": i, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


TOOLS = [
    {"type": "function", "function": {"name": "lookup", "description": "Look a city up.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "sh", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"cmd": {"type": "string", "description": "the command"}, "timeout": {"type": "number"}, "flags": {"type": "array", "items": {"type": "string"}}, "opts": {"type": "object", "properties": {"a": {"type": "boolean"}}}}, "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "noargs", "description": "No parameters", "parameters": {"type": "object", "properties": {}}}},
]
UNI = "Zürich — 東京 😀👩‍👩‍👧 e\u0301 ñ ß \u200b\u00a0 tab\there  two  spaces\n\n\nthree newlines \r\n crlf 1234567890 ½ ١٢٣ x²"
SPECIAL = "literal <think>x</think> and <|im_end|> and <|im_start|>user and <tool_call> and </tool_call> <tool_response> and <|endoftext|> <|vision_start|>"
CODE = "def f(x):\n    return {'a': [1, 2, 3], \"b\": None}  # comment\n\n\nprint(f(2))\n" * 6

C = []
def add(name, py_drop=(), **req):
    """py_drop: request keys the mock engine refuses (it knows fewer GEN keys than the real engine) and that do not touch the prompt:
    Python gets the request without them, Rust gets it whole."""
    full = {"model": "x", "max_tokens": 8, **req}
    C.append({"name": name, "req": full, "py": {k: v for k, v in full.items() if k not in py_drop}})

add("plain", messages=[U("hello")])
add("system", messages=[S("You are terse."), U("hi")])
add("multi", messages=[S("sys"), U("a"), A("b"), U("c"), A("d"), U("e")])
for eff in ["low", "medium", "high", "xhigh", "max", "off", "none", "minimal", "disabled"]:
    add(f"effort-{eff}", messages=[U("q")], reasoning_effort=eff)
add("effort-bogus", messages=[U("q")], reasoning_effort="bogus")
add("effort-reasoning-obj", messages=[U("q")], reasoning={"effort": "low"})
add("kw-enable-thinking-false", messages=[U("q")], chat_template_kwargs={"enable_thinking": False})
add("kw-enable-thinking-true-low", messages=[U("q")], chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
add("kw-conflict", messages=[U("q")], chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "high"})
add("kw-preserve-false", messages=[U("a"), A("b", reasoning_content="think 1"), U("c"), A("d", reasoning_content="think 2"), U("e")], chat_template_kwargs={"preserve_thinking": False})
add("kw-preserve-true", messages=[U("a"), A("b", reasoning_content="think 1"), U("c"), A("d", reasoning_content="think 2"), U("e")])
add("reasoning-history-off", messages=[U("a"), A("b", reasoning_content="think 1"), U("c")], reasoning_effort="off")
add("empty-assistant", messages=[U("a"), A(""), U("b")])
add("null-assistant", messages=[U("a"), A(None), U("b")])
add("empty-user", messages=[U("")])
add("unicode", messages=[U(UNI)])
add("unicode-system", messages=[S(UNI), U(UNI), A(UNI), U("ok")])
add("special-tokens-in-text", messages=[U(SPECIAL), A(SPECIAL), U(SPECIAL)])
add("code", messages=[U(CODE), A("```python\n" + CODE + "```"), U("explain")])
add("content-parts", messages=[{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": " part two"}]}])
add("developer-role", messages=[{"role": "developer", "content": "dev rules"}, U("hi")])
add("two-users", messages=[U("a"), U("b")])
add("two-systems", messages=[S("a"), S("b"), U("c")])
add("system-late", messages=[U("a"), S("late system"), U("b")])
add("tools-declared", messages=[U("weather in Bern?")], tools=TOOLS)
add("tools-auto", messages=[U("weather in Bern?")], tools=TOOLS, tool_choice="auto")
add("tools-none", messages=[U("weather in Bern?")], tools=TOOLS, tool_choice="none")
add("tools-required", messages=[U("weather in Bern?")], tools=TOOLS, tool_choice="required")
add("tools-forced", messages=[U("weather in Bern?")], tools=TOOLS, tool_choice={"type": "function", "function": {"name": "lookup"}}, reasoning_effort="off")
add("tools-forced-thinking", messages=[U("weather in Bern?")], tools=TOOLS, tool_choice={"type": "function", "function": {"name": "lookup"}})
add("tools-system", messages=[S("You can use tools."), U("go")], tools=TOOLS)
loop = [U("list files then count them"),
        A(None, tool_calls=[call("c1", "sh", {"cmd": "ls -la", "timeout": 5, "flags": ["-a", "-l"], "opts": {"a": True}})]),
        T("c1", "total 3\n-rw-r--r-- 1 a a 10 x.txt\n"),
        A("There are 3 entries.", tool_calls=[call("c2", "sh", {"cmd": "ls | wc -l"}), call("c3", "noargs", {})], reasoning_content="I should count."),
        T("c2", "3"), T("c3", "ok"),
        U("thanks, now say hi")]
add("tool-loop", messages=loop, tools=TOOLS)
add("tool-loop-preserve-false", messages=loop, tools=TOOLS, chat_template_kwargs={"preserve_thinking": False})
add("tool-args-string", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", '{"cmd": "echo \\"hi\\" && ls", "timeout": 2.5}')]), T("c1", "hi"), U("again")], tools=TOOLS)
add("tool-args-unicode", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", {"cmd": "echo '" + UNI + "'"})]), T("c1", UNI), U("again")], tools=TOOLS)
add("tool-args-nested", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", {"cmd": "x", "opts": {"a": False}, "flags": []})]), T("c1", "r"), U("y")], tools=TOOLS)
add("tool-args-undeclared-name", messages=[U("x"), A(None, tool_calls=[call("c1", "gone", {"q": 1})]), T("c1", "r"), U("y")], tools=TOOLS)
add("tool-args-empty", messages=[U("x"), A(None, tool_calls=[call("c1", "noargs", {})]), T("c1", ""), U("y")], tools=TOOLS)
add("tool-no-declared-tools", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", {"cmd": "ls"})]), T("c1", "r"), U("y")])
add("tool-result-multiline", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", {"cmd": "cat"})]), T("c1", CODE), U("y")], tools=TOOLS)
add("tool-result-parts", messages=[U("x"), A(None, tool_calls=[call("c1", "sh", {"cmd": "cat"})]), {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, U("y")], tools=TOOLS)
add("sampling-kw", messages=[U("q")], temperature=0.3, top_p=0.5, top_k=5, seed=3, presence_penalty=0.5)
add("stop-strings", messages=[U("q")], stop=["\n\n", "END"])
add("max-completion", messages=[U("q")], max_completion_tokens=12, max_tokens=None)
add("logprobs", py_drop=("logprobs", "top_logprobs"), messages=[U("q")], logprobs=True, top_logprobs=3)
add("logit-bias", py_drop=("logit_bias",), messages=[U("q")], logit_bias={"1234": -100})
add("bad-role", messages=[{"role": "robot", "content": "x"}])
add("no-messages", messages=[])
add("bad-tool-choice", messages=[U("q")], tools=TOOLS, tool_choice={"type": "function", "function": {"name": "missing"}})
add("tool-choice-unknown-word", messages=[U("q")], tools=TOOLS, tool_choice="sometimes")
add("tool-choice-required-no-tools", messages=[U("q")], tool_choice="required")
add("tool-choice-required-off", messages=[U("q")], tools=TOOLS, tool_choice="required", reasoning_effort="off")
add("tool-choice-required-one-tool-off", messages=[U("q")], tools=TOOLS[:1], tool_choice="required", reasoning_effort="off")
add("tool-choice-flat-named-off", messages=[U("q")], tools=TOOLS, tool_choice={"type": "function", "name": "sh"}, reasoning_effort="off")
add("tool-choice-anthropic-any-off", messages=[U("q")], tools=TOOLS, tool_choice={"type": "any"}, reasoning_effort="off")
add("tool-choice-anthropic-tool-off", messages=[U("q")], tools=TOOLS, tool_choice={"type": "tool", "name": "lookup"}, reasoning_effort="off")
add("n-2", messages=[U("q")], n=2)

# long chats: a tool loop grown to ~long-tokens tokens (what the soak and chatus produce)
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split()
def para(n): return " ".join(rng.choice(words) + rng.choice(["", ",", ".", "\n", "  "]) for _ in range(n))
def long_chat(tokens, uni=False):
    ms = [S("You are a careful engineer. " + para(60)), U("Start the task. " + para(80))]
    n = 0; i = 0
    while n < tokens:
        i += 1
        body = para(rng.randint(40, 400)) + (UNI if uni and i % 7 == 0 else "")
        ms.append(A(para(rng.randint(5, 60)), tool_calls=[call(f"c{i}", "sh", {"cmd": f"grep -n {rng.choice(words)} file{i}.txt", "timeout": i % 9})], reasoning_content=para(30) if i % 3 == 0 else None))
        ms.append(T(f"c{i}", body))
        if i % 5 == 0:
            ms.append(U(para(20)))
        n += len(body) // 4 + 40
    ms.append(U("Summarise."))
    return ms
add("long-tools", messages=long_chat(a.long_tokens), tools=TOOLS)
add("long-unicode", messages=long_chat(a.long_tokens // 3, uni=True), tools=TOOLS, reasoning_effort="low")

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
