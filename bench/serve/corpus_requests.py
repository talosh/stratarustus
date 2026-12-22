#!/usr/bin/env python3
"""The request corpus shared by rust_corpus_check.py (prompt ids) and rust_chain_check.py (normalised messages and hash chain)."""
import json, random


def build(long_tokens=60000):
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
    def add(name, py_drop=(), norm_only=False, **req):
        """py_drop: request keys the mock engine refuses (it knows fewer GEN keys than the real engine) and that do not touch the prompt:
        Python gets the request without them, Rust gets it whole."""
        full = {"model": "x", "max_tokens": 8, **req}
        C.append({"name": name, "req": full, "py": {k: v for k, v in full.items() if k not in py_drop}, "norm_only": norm_only})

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
    add("tools-shuffled-set-seen-before", messages=[U("weather in Bern?")], tools=[TOOLS[2], TOOLS[0], TOOLS[1]])
    add("tools-shuffled-again", messages=[U("weather in Bern?")], tools=[TOOLS[1], TOOLS[2], TOOLS[0]])
    add("tools-new-set-order-one", messages=[U("x")], tools=[TOOLS[2], TOOLS[1]])
    add("tools-new-set-order-two", messages=[U("x")], tools=[TOOLS[1], TOOLS[2]])
    add("tools-duplicate-names", messages=[U("x")], tools=[TOOLS[1], TOOLS[1]])
    add("tools-no-name", messages=[U("x")], tools=[{"type": "function", "function": {"parameters": {}}}])
    add("tools-bad-schema", messages=[U("x")], tools=[{"type": "function", "function": {"name": "a", "parameters": "string"}}])
    add("tools-anthropic-shape", messages=[U("x")], tools=[{"name": "a", "description": "d", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}])
    add("tools-odd-name", messages=[U("x")], tools=[{"type": "function", "function": {"name": "mcp.server:tool-1", "parameters": {"type": "object", "properties": {}}}}])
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


    # --- normalisation edges (the server repairs, reorders and renames; the hash chain depends on all of it)
    def calls_msg(*cs, **k): return A(None, tool_calls=list(cs), **k)
    for nm, raw in [("cut-string", '{"cmd": "echo hel'), ("cut-number", '{"timeout": 12'), ("cut-after-key", '{"cmd": "x", "ti'), ("cut-escape", '{"cmd": "a\\u00'),
                    ("trailing-comma", '{"cmd": "ls",}'), ("single-quotes", "{'cmd': 'ls', 'ok': True, 'n': None}"), ("not-json", "run ls"), ("empty-obj-text", "{}"),
                    ("json-list", "[1, 2]"), ("json-number", "5"), ("bare-cut", "{cut"), ("whitespace", "   "), ("nested-cut", '{"opts": {"a": tru'),
                    ("unicode-keys", '{"é": 1, "z": 2, "a": 3, "日本": 4}'), ("floats", '{"timeout": 2.5, "x": 1e-7, "y": 1e20, "z": 100.0, "w": 0.0001, "v": -0.5, "u": 123456789012345678}')]:
        add(f"args-{nm}", norm_only=True, messages=[U("x"), calls_msg(call("c1", "sh", raw)), T("c1", "r"), U("y")], tools=TOOLS)
    add("args-declared-arguments-param", norm_only=True, messages=[U("x"), calls_msg(call("c1", "wrap", '{"arguments": "x", "cut')), T("c1", "r"), U("y")],
        tools=[{"type": "function", "function": {"name": "wrap", "parameters": {"type": "object", "properties": {"arguments": {"type": "string"}}}}}])
    add("args-object", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "sh", "arguments": {"cmd": "ls", "n": 2.0}}}]), T("c1", "r"), U("y")], tools=TOOLS)
    add("args-list-raw", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "sh", "arguments": [1, {"a": "é"}]}}]), T("c1", "r"), U("y")], tools=TOOLS)
    add("args-number-raw", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "sh", "arguments": 5}}]), T("c1", "r"), U("y")], tools=TOOLS)
    add("args-null", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "sh", "arguments": None}}]), T("c1", "r"), U("y")], tools=TOOLS)
    add("call-flat", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"id": "c1", "name": "sh", "arguments": '{"cmd": "ls"}'}]), T("c1", "r"), U("y")], tools=TOOLS)
    add("call-namespaced-tool", norm_only=True, messages=[U("x"), calls_msg(call("c1", "ns.sh", '{"cmd": "ls')), T("c1", "r"), U("y")], tools=[{"type": "namespace", "name": "ns", "tools": [TOOLS[1]]}])
    add("tool-results-reordered", messages=[U("x"), calls_msg(call("a", "sh", {"cmd": "1"}), call("b", "sh", {"cmd": "2"}), call("c", "noargs", {})), T("c", "rc"), T("a", "ra"), T("b", "rb"), U("y")], tools=TOOLS)
    add("tool-results-dup-ids", norm_only=True, messages=[U("x"), calls_msg(call("a", "sh", {"cmd": "1"}), call("a", "sh", {"cmd": "2"})), T("a", "r1"), T("a", "r2"), U("y")], tools=TOOLS)
    add("tool-results-missing", norm_only=True, messages=[U("x"), calls_msg(call("a", "sh", {"cmd": "1"}), call("b", "sh", {"cmd": "2"})), T("b", "rb"), U("y")], tools=TOOLS)
    add("tool-results-unknown-id", norm_only=True, messages=[U("x"), calls_msg(call("a", "sh", {"cmd": "1"})), T("zzz", "r"), U("y")], tools=TOOLS)
    add("tool-results-no-ids", norm_only=True, messages=[U("x"), A(None, tool_calls=[{"type": "function", "function": {"name": "sh", "arguments": "{}"}}, {"type": "function", "function": {"name": "sh", "arguments": "{}"}}]), {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"}, U("y")], tools=TOOLS)
    add("tool-after-user", norm_only=True, messages=[U("x"), T("c1", "orphan"), U("y")])
    add("messages-as-string", norm_only=True, messages=json.dumps([U("a"), A("b"), U("c")]))
    add("tool-calls-as-string", norm_only=True, messages=[U("x"), {"role": "assistant", "content": None, "tool_calls": json.dumps([call("c1", "sh", {"cmd": "ls"})])}, T("c1", "r"), U("y")], tools=TOOLS)
    add("developer-first-late", norm_only=True, messages=[{"role": "developer", "content": "d1"}, U("a"), {"role": "developer", "content": "d2"}, S("s3"), U("b")])
    add("content-refusal", norm_only=True, messages=[U("a"), {"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}, {"type": "text", "text": "ok"}]}, U("b")])
    add("content-refusal-empty", norm_only=True, messages=[U("a"), {"role": "assistant", "content": [{"type": "refusal"}]}, U("b")])
    add("content-untyped-part", norm_only=True, messages=[{"role": "user", "content": [{"text": "no type"}, {"type": "file", "file": {}}, {"type": "input_text", "text": " it"}, "str"]}])
    add("content-bad-text", norm_only=True, messages=[{"role": "user", "content": [{"type": "text", "text": 5}]}])
    add("content-number", norm_only=True, messages=[{"role": "user", "content": 5}])
    add("content-system-parts", norm_only=True, messages=[{"role": "system", "content": [{"type": "text", "text": "s"}, {"type": "image_url", "image_url": {"url": "x"}}]}, U("a")])
    img = "data:image/png;base64,AAAA"
    add("images-openai", norm_only=True, messages=[{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": img}}, {"type": "image_url", "image_url": img}]}])
    add("images-anthropic", norm_only=True, messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}, {"type": "image", "source": {"type": "url", "url": "http://x/y.png"}}, {"type": "input_image", "image_url": "file.png"}, {"type": "text", "text": "t"}]}])
    add("images-in-tool-and-assistant", norm_only=True, messages=[U("a"), A(None, tool_calls=[call("c", "sh", {})]), {"role": "tool", "tool_call_id": "c", "content": [{"type": "image_url", "image_url": {"url": img}}, {"type": "text", "text": "shot"}]}, {"role": "assistant", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": img}}]}])
    add("reasoning-fields", norm_only=True, messages=[U("a"), A("b", reasoning_content="r1", reasoning="r2"), {"role": "tool", "tool_call_id": "z", "content": "t", "reasoning_content": "ignored"}, U("c")])
    add("roles-odd", norm_only=True, messages=[{"content": "no role"}, {"role": None, "content": "x"}, {"role": "function", "content": "f", "name": "n"}, U("u")])
    add("empty-tool-calls-list", norm_only=True, messages=[U("a"), {"role": "assistant", "content": "x", "tool_calls": []}, U("b")])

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
    add("long-tools", messages=long_chat(long_tokens), tools=TOOLS)
    add("long-unicode", messages=long_chat(long_tokens // 3, uni=True), tools=TOOLS, reasoning_effort="low")


    return C
