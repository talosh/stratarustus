"""The cases of rust_api_check.py: (name, path, body, [the engine's script for each pass], optional headers)."""
import json

END = "<|im_end|>"
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
U = lambda c: {"role": "user", "content": c}
param = lambda k, v: f"<parameter={k}>\n{v}\n</parameter>\n"
call = lambda name, body: f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"
GOOD = call("read_file", param("path", "a.txt"))
OFF = {"reasoning_effort": "off"}
CHAT = "/v1/chat/completions"


def chat(name, passes, **extra):
    return (name, CHAT, {"model": "x", "messages": [U("go")], "max_tokens": 4000, **extra}, passes)


T = {"tools": TOOLS, **OFF}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "x": 1.5}}}
OBJ = {"type": "json_object"}
SETS = {}
SETS["markup"] = [
    chat("no messages", [], messages=[]),
    chat("undeclared", ["Let me look.\n" + call("open_file", param("path", "a")) + END], **T),
    chat("undeclared, close to a tool", [call("serach", param("q", "a")) + END], **T),
    chat("undeclared twice", [call("bogus", param("q", "a")) + "\n" + call("other", param("q", "a")) + END], **T),
    chat("cut off", ["Hi.\n<tool_call>\n<function=" + END], **T),
    chat("unreadable block", ["<tool_call>\nnot a call\n</tool_call>" + END], **T),
    chat("undeclared, then text after it", [call("open_file", param("path", "a")) + "\nThat is how it looks." + END], **T),
    chat("undeclared in a code fence", ["```\n" + call("open_file", param("path", "a")) + "\n```" + END], **T),
    chat("undeclared after thinking", ["I should look.\n</think>\n\n" + call("open_file", param("path", "a")) + END], tools=TOOLS),
    chat("call cut by the limit", ["Go.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsome/long"], **T),
    chat("forced call, broken", ["<parameter=nothing\n" + END], **T, tool_choice={"type": "function", "function": {"name": "read_file"}}),
    chat("a good call", [GOOD + END], **T),
    chat("no tools: markup is text", [call("open_file", param("path", "a")) + END], **OFF),
    chat("tool_choice none as an object", ["Plain." + END], tools=TOOLS, tool_choice={"type": "none"}, **OFF),
    chat("stop string inside a held block", ["Hi\n<tool_call>\nabc STOP def" + END], stop=["STOP"], **T),
]
SETS["structured"] = [
    chat("object, plain", ['{"n": 1.0, "s": "é\\n"}' + END], response_format=OBJ, **OFF),
    chat("object, fenced", ['```json\n{"n": [1, 2]}\n```' + END], response_format=OBJ, **OFF),
    chat("schema, thinking", ['Easy.\n</think>\n\n{"n": 3}' + END], response_format=SCHEMA),
    chat("schema, system message", ['{"n": 3}' + END], response_format=SCHEMA, messages=[{"role": "system", "content": "Be brief."}, U("go")], **OFF),
    chat("not JSON", ["I cannot do that." + END], response_format=OBJ, **OFF),
    chat("an array", ["[1, 2]" + END], response_format=OBJ, **OFF),
    chat("a key twice", ['{"a": 1, "a": 2}' + END], response_format=OBJ, **OFF),
    chat("cut by the limit", ['{"n": 1, "s": "abc'], response_format=OBJ, **OFF),
    chat("a tool call first", ["Looking.\n" + GOOD + END], response_format=SCHEMA, **T),
    chat("tools, but an answer", ['{"n": 4}' + END], response_format=SCHEMA, **T),
    chat("latex escapes", ['{"t": "\\alpha \\beta"}' + END], response_format={**OBJ, "repair_latex_escapes": True}, **OFF),
    chat("logprobs asked", ['{"n":5}' + END], response_format=OBJ, logprobs=True, top_logprobs=1, **OFF),
    chat("usage in its own chunk", ['{"n": 6}' + END], response_format=OBJ, stream_options={"include_usage": True}, **OFF),
    chat("text format", ["Hello." + END], response_format={"type": "text"}, **OFF),
    *[chat("refused: " + n, [], response_format=f) for n, f in {
        "a word": "json", "no type": {}, "unknown type": {"type": "xml"}, "no schema": {"type": "json_schema"}, "no name": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        "array root": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "array"}}}, "strict word": {"type": "json_schema", "json_schema": {"name": "a", "strict": "yes", "schema": {"type": "object"}}},
        "remote ref": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object", "properties": {"x": {"$ref": "http://x/y"}}}}}}.items()],
]

# ---------------------------------------------------------------------------------------------------- Anthropic's Messages API
MSG, COUNT = "/v1/messages", "/v1/messages/count_tokens"
ATOOLS = [{"name": "read_file", "description": "Read.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}},
          {"name": "search", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}]
NOTHINK = {"thinking": {"type": "disabled"}}
A = lambda *blocks: {"role": "assistant", "content": list(blocks)}
R = lambda *blocks: {"role": "user", "content": list(blocks)}
txt = lambda t: {"type": "text", "text": t}
use = lambda i, name, **inp: {"type": "tool_use", "id": i, "name": name, "input": inp}
res = lambda i, content, **kw: {"type": "tool_result", "tool_use_id": i, "content": content, **kw}


def msg(name, passes, path=MSG, **extra):
    return (name, path, {"model": "x", "messages": [U("go")], "max_tokens": 4000, **extra}, passes)


AT = {"tools": ATOOLS, **NOTHINK}
LOOP = [U("go"), A({"type": "thinking", "thinking": "Look first.", "signature": "s"}, txt("Reading."), use("t1", "read_file", path="a", lines=3), use("t2", "search", q="b")),
        R(res("t2", "two"), res("t1", [txt("one"), txt(" more")]), txt("and now?"))]
LATER = [{**ATOOLS[0]}, {**ATOOLS[1], "defer_loading": True}]
ADD = {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": "late", "description": "Added.", "input_schema": {"type": "object", "properties": {"z": {"type": "string"}}}}}}
BILL = "x-anthropic-billing-header: cc_version=2.1.3.abc; cc_entrypoint=cli; cch=12ab3;\nYou are Claude Code."
SETS["messages"] = [
    msg("plain", ["Hello there." + END], **NOTHINK),
    msg("thinking by default", ["Easy.\n</think>\n\nHello." + END]),
    msg("thinking never closed", ["Just this text" + END]),
    msg("cut by the limit", ["Hello there"], **NOTHINK),
    msg("a stop sequence", ["one STOP two" + END], stop_sequences=["STOP"], **NOTHINK),
    msg("one call", ["Let me look.\n" + GOOD + END], **AT),
    msg("two calls", [GOOD + "\n" + call("search", param("q", "é\"\\")) + END], **AT),
    msg("a call after thinking", ["Look.\n</think>\n\n" + GOOD + END], tools=ATOOLS),
    msg("an undeclared call", [call("nope", param("q", "a")) + END], **AT),
    msg("a call cut by the limit", ["<tool_call>\n<function=read_file>\n<parameter=path>\nlong/pa"], **AT),
    msg("tool_choice any", [call("search", param("q", "a"))[len("<tool_call>\n"):] + END], tool_choice={"type": "any"}, **AT),
    msg("tool_choice tool", [param("q", "a") + "</function>\n</tool_call>" + END], tool_choice={"type": "tool", "name": "search"}, **AT),
    msg("tool_choice none", ["No." + END], tool_choice={"type": "none"}, **AT),
    msg("a tool loop, results out of order", ["Done." + END], messages=LOOP, **AT),
    msg("a call of a tool no longer listed", [call("old", param("a", "1")) + END], messages=[U("go"), A(use("t1", "old", a="1")), R(res("t1", "ok"))], **AT),
    msg("system as text", ["Ok." + END], system="Be brief.", **NOTHINK),
    msg("system as blocks", ["Ok." + END], system=[txt("Be "), txt("brief.")], **NOTHINK),
    msg("the billing header", ["Ok." + END], system=BILL, **NOTHINK),
    msg("a late system message", ["Ok." + END], messages=[U("a"), A(txt("b")), {"role": "system", "content": "note"}, U("c")], **NOTHINK),
    msg("deferred tools and a reference", [call("search", param("q", "a")) + END], messages=[U("go"), A(use("t1", "read_file", path="a")), R(res("t1", [{"type": "tool_reference", "tool_name": "search"}]))], tools=LATER, **NOTHINK),
    msg("a deferred name nobody declared", [call("nope", param("q", "a")) + END], tools=LATER, **NOTHINK),
    msg("a tool added in the conversation", [call("late", param("z", "a")) + END], messages=[U("go"), {"role": "system", "content": [ADD, txt("x"), ADD]}, U("on")], **AT),
    msg("effort low", ["a\n</think>\n\nb" + END], output_config={"effort": "low"}),
    msg("effort max", ["a\n</think>\n\nb" + END], output_config={"effort": "max"}),
    msg("budget 1024", ["a\n</think>\n\nb" + END], thinking={"type": "enabled", "budget_tokens": 1024}),
    msg("budget 4096", ["a\n</think>\n\nb" + END], thinking={"type": "enabled", "budget_tokens": 4096}),
    msg("budget 20000", ["a\n</think>\n\nb" + END], thinking={"type": "enabled", "budget_tokens": 20000}),
    msg("adaptive thinking", ["a\n</think>\n\nb" + END], thinking={"type": "adaptive"}),
    msg("unknown blocks", ["Ok." + END], messages=[R({"type": "document", "source": {}}, txt("read it"), {"type": "server_tool_use", "id": "x"})], **NOTHINK),
    msg("the doubled path", ["Ok." + END], path="/v1/v1/messages", **NOTHINK),
    *[msg("refused: " + n, [], **{**NOTHINK, **e}) for n, e in {
        "messages is a word": {"messages": "x"}, "messages is a number": {"messages": 3}, "a tool with no name": {"tools": [{"input_schema": {}}]}, "tools is a word": {"tools": "x"},
        "a schema that is a list": {"tools": [{"name": "a", "input_schema": []}]}, "content is a number": {"messages": [U(3)]}, "text is a number": {"messages": [R({"type": "text", "text": 3})]},
        "a result that is a number": {"messages": [R(res("t", 3))]}, "thinking is a number": {"messages": [A({"type": "thinking", "thinking": 3}), U("x")]},
        "temperature is a word": {"temperature": "hot"}, "max_tokens is a fraction": {"max_tokens": 2.5}, "effort is unknown": {"thinking": None, "output_config": {"effort": "huge"}}}.items()],
    msg("no messages", ["Hello." + END], messages=[], **NOTHINK),
    ("count: plain", COUNT, {"model": "x", "messages": [U("go")]}, []),
    ("count: a tool loop", COUNT, {"model": "x", "messages": LOOP, "tools": ATOOLS, "system": "Be brief."}, []),
    ("count: refused", COUNT, {"model": "x", "messages": 3}, []),
    ("not JSON", MSG, "{", []),
    ("not an object", MSG, "[1]", []),
]
# the count has no stream
SETS["messages"] = [(n, p, {**b, "stream": False} if p == COUNT else b, w) for n, p, b, w in SETS["messages"]]

# ---------------------------------------------------------------------------------------------------- OpenAI's Responses API
RESP = "/v1/responses"
LOW = {"reasoning": {"effort": "none"}}
RTOOLS = [{"type": "function", "name": "read_file", "description": "Read.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}}}},
          {"type": "namespace", "name": "docs", "description": "The docs.", "tools": [{"name": "find", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}, {"type": "custom", "name": "run", "description": "Runs."}]},
          {"type": "custom", "name": "patch", "description": "Apply.", "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}},
          {"type": "web_search"}, {"type": "tool_search", "execution": "client", "description": "Find tools."}, {"type": "tool_search"}]


def resp(name, passes, **extra):
    return (name, RESP, {"model": "x", "input": "go", "max_output_tokens": 4000, **extra}, passes)


I = lambda role, content: {"type": "message", "role": role, "content": content}
fcall = lambda i, name, args, **kw: {"type": "function_call", "call_id": i, "name": name, "arguments": args, **kw}
fout = lambda i, out: {"type": "function_call_output", "call_id": i, "output": out}
think = lambda t: {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": t}]}
RT = {"tools": RTOOLS, **LOW}
FOUND = {"type": "tool_search_output", "call_id": "s1", "tools": [{"type": "namespace", "name": "mail", "description": "Mail.", "tools": [{"type": "function", "name": "send", "parameters": {"type": "object", "properties": {"to": {"type": "string"}}}}]}, {"type": "function", "name": "later"}]}
SEARCH = {"type": "tool_search_call", "call_id": "s1", "execution": "client", "arguments": {"query": "mail"}}
import base64 as _b, json as _j
SEALED = "strata.r1:" + _b.b64encode(_j.dumps({"text": "sealed thought é"}, ensure_ascii=False).encode()).decode()
RSCHEMA = {"text": {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": SCHEMA["json_schema"]["schema"]}}}
SETS["responses"] = [
    resp("plain", ["Hello there." + END], **LOW),
    resp("thinking by default", ["Easy.\n</think>\n\nHello." + END]),
    resp("thinking, encrypted wanted", ["Easy \u00e9.\n</think>\n\nHello." + END], include=["reasoning.encrypted_content"], reasoning={"effort": "low", "summary": "auto"}),
    resp("cut by the limit", ["Hello there"], **LOW),
    resp("cut in the thinking", ["Hmm, let"]),
    resp("no cap", ["Ok." + END], **{**LOW, "max_output_tokens": -1}),
    resp("a whole float cap", ["Ok." + END], **{**LOW, "max_output_tokens": 4096.0}),
    resp("one call", ["Let me look.\n" + GOOD + END], **RT),
    resp("two calls after thinking", ["Look.\n</think>\n\n" + GOOD + "\n" + call("docs.find", param("q", "\u00e9\"")) + END], tools=RTOOLS),
    resp("a custom call", [call("patch", param("input", "line 1\nline 2")) + END], **RT),
    resp("a custom call in a namespace", [call("docs.run", param("input", "ls")) + END], **RT),
    resp("a custom call without input", [call("patch", param("other", "x")) + END], **RT),
    resp("a client tool search", [call("tool_search", param("query", "mail")) + END], **RT),
    resp("an undeclared call", [call("nope", param("q", "a")) + END], **RT),
    resp("a call cut by the limit", ["<tool_call>\n<function=read_file>\n<parameter=path>\nlong/pa"], **RT),
    resp("a custom call cut by the limit", ["<tool_call>\n<function=patch>\n<parameter=input>\nlong/pa"], **RT),
    resp("tool_choice required", [call("read_file", param("path", "a"))[len("<tool_call>\n"):] + END], tool_choice="required", **RT),
    resp("tool_choice by name", [param("path", "a") + "</function>\n</tool_call>" + END], tool_choice={"type": "function", "name": "read_file"}, **RT),
    resp("tool_choice none", ["No." + END], tool_choice="none", **RT),
    resp("tool_choice none as an object", ["No." + END], tool_choice={"type": "none"}, **RT),
    resp("the echoed settings", ["Ok." + END], instructions="Be brief.", metadata={"a": "b"}, temperature=0.5, top_p=0.9, parallel_tool_calls=False, user="me", store=True, **LOW),
    resp("a conversation", ["Done." + END], instructions="Be brief.", input=[I("developer", "Rules."), I("user", [{"type": "input_text", "text": "go"}, {"type": "input_text", "text": " on"}]), think("Look."), I("assistant", [{"type": "output_text", "text": "Reading."}]),
         fcall("c1", "read_file", '{"path": "a"}'), fcall("c2", "find", '{"q": "b"}', namespace="docs"), fout("c2", "two"), fout("c1", [{"type": "input_text", "text": "one"}]), I("system", "late note"), I("user", "next")], **RT),
    resp("reasoning sealed by this server", ["Ok." + END], input=[I("user", "a"), {"type": "reasoning", "summary": [], "encrypted_content": SEALED}, I("assistant", "b"), {"type": "reasoning", "summary": [], "encrypted_content": "gAAAAAother"}, I("assistant", "c"), I("user", "d")], **LOW),
    resp("odd arguments", ["Ok." + END], input=[I("user", "a"), fcall("1", "read_file", "[1, 2]"), fcall("2", "read_file", '{"path": "a", "li'), fcall("3", "read_file", "plain"), fcall("4", "read_file", {"path": "o"}), fcall("5", "read_file", ""),
         fout("5", {"a": 1.0, "b": "\u00e9"}), fout("1", "x"), fout("9", "?"), fout("2", None)], **RT),
    resp("custom calls in the history", ["Ok." + END], input=[I("user", "a"), {"type": "custom_tool_call", "call_id": "1", "name": "patch", "input": "x"}, {"type": "custom_tool_call_output", "call_id": "1", "output": "ok"}], **RT),
    resp("agents", ["Ok." + END], input=[I("user", "a"), {"type": "multi_agent_call", "call_id": "1", "action": "spawn", "arguments": "{}"}, {"type": "agent_message", "author": "w1", "content": [{"type": "input_text", "text": "half"}]},
         {"type": "multi_agent_call_output", "call_id": "1", "output": "started"}, {"type": "agent_message", "content": [{"type": "input_text", "text": "Message Type: x\n"}, {"type": "encrypted_content", "encrypted_content": "gAAAAA" + "a" * 80}, {"type": "encrypted_content", "encrypted_content": "plain task"}]},
         {"type": "agent_message", "content": "to me"}], **LOW),
    resp("a search and a found tool", [call("mail.send", param("to", "me")) + END], input=[I("user", "a"), SEARCH, FOUND], **RT),
    resp("a tool found twice", ["Ok." + END], input=[I("user", "a"), SEARCH, FOUND, {**SEARCH, "call_id": "s2"}, {**FOUND, "call_id": "s2"}, {**SEARCH, "call_id": "s3"}, {"type": "tool_search_output", "call_id": "s3", "tools": []}], **RT),
    resp("additional tools", [call("extra", param("a", "b")) + END], input=[I("user", "a"), {"type": "additional_tools", "tools": [{"type": "function", "name": "extra", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]}], **LOW),
    resp("a call of a tool no longer listed", [call("old.one", param("a", "1")) + END], input=[I("user", "go"), fcall("t1", "one", '{"a": "1"}', namespace="old"), fout("t1", "ok")], **RT),
    resp("a compaction trigger", ["Ok." + END], input=[I("user", "a"), {"type": "compaction_trigger"}, {"type": "compaction_trigger", "prompt": "Sum up."}, {"type": "compaction_trigger", "content": "Now."}], **LOW),
    resp("a stop string", ["one STOP two" + END], stop=["STOP"], **LOW),
    resp("a schema", ['{"n": 3}' + END], **RSCHEMA, **LOW),
    resp("a schema, thinking", ['Easy.\n</think>\n\n```json\n{"n": 3}\n```' + END], **RSCHEMA),
    resp("a schema, not JSON", ["No." + END], **RSCHEMA, **LOW),
    resp("a schema, cut", ['{"n": 3'], **RSCHEMA, **LOW),
    resp("a schema, a call first", ["Looking.\n" + GOOD + END], **RSCHEMA, **RT),
    resp("text format text", ["Ok." + END], text={"format": {"type": "text"}, "verbosity": "low"}, **LOW),
    resp("another family's model", [], **{**LOW, "model": "hy4-flash-sq-64"}),
    ("a stored response", RESP + "/resp_1/cancel", {"stream": False}, []),
    *[resp("refused: " + n, [], **{**LOW, **e}) for n, e in {
        "no input": {"input": None}, "input is a number": {"input": 3}, "an item is a word": {"input": ["x"]}, "an unknown item": {"input": [{"type": "xyz"}]}, "an item without a type": {"input": [{"a": 1}]},
        "an unknown role": {"input": [I("robot", "x")]}, "an item reference": {"input": [{"type": "item_reference", "id": "x"}]}, "a file part": {"input": [I("user", [{"type": "input_file", "file_id": "x"}])]},
        "a picture by id": {"input": [I("user", [{"type": "input_image", "file_id": "x"}])]}, "damaged sealed thinking": {"input": [{"type": "reasoning", "encrypted_content": "strata.r1:!!!!"}]}, "a call without a name": {"input": [{"type": "function_call", "call_id": "1"}]},
        "previous_response_id": {"previous_response_id": "x"}, "conversation": {"conversation": "x"}, "background": {"background": True}, "prompt": {"prompt": {"id": "x"}}, "a fraction of a token": {"max_output_tokens": 2.5},
        "reasoning is a word": {"reasoning": "high"}, "an unknown effort": {"reasoning": {"effort": "huge"}}, "tools is a word": {"tools": "x"}, "a tool without a type": {"tools": [{"name": "x"}]}, "a tool without a name": {"tools": [{"type": "function"}]},
        "text is a word": {"text": "x"}, "an unknown format": {"text": {"format": {"type": "xml"}}}, "a schema without a name": {"text": {"format": {"type": "json_schema", "schema": {}}}}, "temperature is a word": {"temperature": "hot"},
        "a bad budget": {"reasoning_budget_tokens": 2.5}, "loop passes": {"loop_passes": 2}}.items()],
]
SETS["markup"] += [chat("another family's model", [], model="inkling-2-mini-sq-10"), chat("a size name", [], model="iq3_s"), chat("this family's size", ["Ok." + END], model="gpt-4", **OFF), chat("loop passes 2", [], loop_passes=2), chat("a bad budget, no thinking", [], reasoning_budget_tokens=2.5, **OFF), chat("ignored fields", ["Ok." + END], n_predict=3, ignore_eos=True, functions=[], thinking={"type": "x"}, output_config={}, strata_effort="x", **OFF)]
SETS["messages"] += [msg("another family's model", [], model="qwen3.6-35b-a3b-q4", **NOTHINK)]

# Every other route. A name that starts with "shape:" compares the keys and the kinds of values only (live numbers). "X-Method" in the headers is the method.
EVIL = {"Origin": "http://evil.example"}
get = lambda path, h=None, name=None: (name or "GET " + path + (" " + json.dumps(h) if h else ""), path, None, [], h or {})
post = lambda path, body=None, h=None, passes=(): ("POST " + path + " " + json.dumps(body)[:60] + (" " + json.dumps(h) if h else ""), path, "" if body is None else body if isinstance(body, str) else {**body, "stream": body.get("stream", False)} if path == CHAT else json.dumps(body), list(passes), h or {})
SAY = {"model": "x", "messages": [U("go")], "max_tokens": 50, **OFF}
SETS["routes"] = [
    *[get(p) for p in ["/", "/web/app.js", "/web/app.css", "/web/nothing.js", "/web/index.html", "/web/../server.py", "/web/favicon.svg", "/web/locales/de.json", "/web/locales/xx.json", "/web/vendor/nothing", "/fonts/none.woff2",
                       "/api-monitor", "/api/requests", "/tool-media/x.png", "/mcp", "/api/expert-heat", "/v1/images/files/x.png", "/nothing", "/v1/nothing", "/settings", "/config", "/settings/", "/health", "/v1/models",
                       "/v1/models/", "/models", "/v1/models/other", "/v1/models/qwen4-35b-a3b-mock", "/props", "/props?model=other", "/v1/responses/resp_1"]],
    *[get(p, name="shape: " + p) for p in ["/status", "/slots", "/v1/status", "/v1/telemetry", "/metrics", "/metrics?requests=all"]],
    post(CHAT, SAY, passes=["Hello there." + END]),
    *[get(p, name="shape: after a reply " + p) for p in ["/status", "/slots", "/v1/status", "/v1/telemetry", "/metrics", "/metrics?requests=all"]],
    # who may ask
    *[get(p, h) for h in (EVIL, {"Host": "evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}) for p in ("/v1/models", "/health", "/", "/settings")],
    *[post(p, b, h) for h in (EVIL, {"Content-Type": "text/plain"}) for p, b in ((CHAT, SAY), ("/settings", {"max_tokens": 5}), ("/config", {"x": 1}), ("/unload", {}), ("/v1/vram", {}), ("/v1/feed", {}), ("/slots/0?action=save", {}))
      if not (p == CHAT and h != EVIL)],
    get("/v1/models", {"X-Method": "OPTIONS", **EVIL}), get("/v1/models", {"X-Method": "OPTIONS"}), get("/settings", {"X-Method": "OPTIONS", **EVIL}),
    *[post(p, {"messages": 3, "input": 3}, h) for p in ("/v1/messages", "/v1/v1/messages", "/v1/messages/count_tokens", "/v1/responses") for h in (EVIL, {"Host": "evil.example"}, {"Content-Type": "text/plain"})],
    # what has no body, or a wrong one
    *[post(p, b) for p in ("/nothing", "/v1/nothing", "/completion", "/v1/images/generations", "/slots/0?action=save", "/slots/0?action=x", "/v1/vram", "/v1/feed", "/settings", "/config") for b in ("[1", [1], {})],
    # settings
    *[post("/settings", b) for b in ({"max_tokens": 7}, {"max_tokens": "x"}, {"max_tokens": 0}, {"temperature": 0.5}, {"temperature": 9}, {"unknown": 1}, {"reasoning_effort": "low"}, {"reasoning_effort": "huge"}, {"seed": 3, "top_p": 0.5, "top_k": 7})],
    get("/settings", name="the settings after the changes"), get("/props", name="props after the changes"), get("/v1/models", name="models after the changes"),
    ("a reply under shared settings", CHAT, {"messages": [U("go")]}, ["Sure.\n</think>\n\nHello." + END]),
    ("an Anthropic reply under shared settings", "/v1/messages", {"messages": [U("go")]}, ["Sure.\n</think>\n\nHello." + END]),
    ("a Responses reply under shared settings", "/v1/responses", {"input": "go"}, ["Sure.\n</think>\n\nHello." + END]),
    *[post("/settings", b) for b in ({"max_tokens": None, "temperature": None, "seed": None, "top_p": None, "top_k": None, "reasoning_effort": None},)],
    get("/settings", name="the settings after the reset"),
    *[post("/config", b) for b in ({"reasoning_effort": "low"}, {"exe": "/bin/true"}, {"open_browser": False}, {"port": 1}, {"thinking": "x"})],
    get("/config", name="the config after the changes"),
    # limits and odd fields
    ("a room of its own", CHAT, {**SAY, "strata_min_completion_tokens": 2000}, ["Ok." + END]),
    ("allowed ids", CHAT, {**SAY, "logprobs": True, "top_logprobs": 2, "allowed_token_ids": [1, 2]}, ["Ok." + END]),
    ("allowed ids outside", CHAT, {**SAY, "logprobs": True, "top_logprobs": 2, "allowed_token_ids": [1, 99999999]}, []),
    ("allowed ids, no logprobs", CHAT, {**SAY, "allowed_token_ids": [1, 99999999]}, ["Ok." + END]),
    # load and unload
    post("/unload", {}), get("/health", name="health when unloaded"), get("/v1/models", name="models when unloaded"), get("/props", name="props when unloaded"), get("/v1/status", name="shape: status when unloaded"),
    post("/unload", {"again": 1}), post("/load", {}), get("/health", name="health when loaded again"), post("/load", {"again": 1}), ("shape: POST /v1/unload", "/v1/unload", "{}", [], {}),
    ("a request loads the engine", CHAT, {**SAY, "stream": False}, ["Hello there." + END]),
    ("shape: POST /v1/load", "/v1/load", "{}", [], {}), post("/v1/vram", {"mib": 100}), post("/v1/vram", {"release": True}),
]

CONFIG = {
    "routes": {},
    "options": {"api_monitor": True, "aliases": ["gpt-4", "my-model"], "strict_model": True, "fit_max_tokens": False, "reasoning_budget_tokens": 30, "anthropic_thinking": "on_request", "allowed_hosts": ["friend.example"],
                "trusted_origins": ["http://good.example"], "cors_origins": ["http://cors.example"], "sampling": {"temperature": 0.7, "repetition_penalty": 1.1}, "env_to_user": True, "repeat_stop_tokens": 8, "answer_room": False},
    "keys": {"KEY": "k1, k2", "telemetry_read_key": "t1"},
    "lazy": {"lazy_load": True, "idle_unload_s": 2, "before_load": "true", "engine_silence_s": 30},
    "queue": {"max_queue": 1, "queue_timeout": 0.3, "DELAY": 0.02},
}
SLOW = {**SAY, "max_tokens": 200, "stream": False}
SLOWLY = "a word " * 40 + END
say = lambda name, passes, h=None, **e: (name, CHAT, {**SAY, "model": "my-model", **e}, passes, h or {})
SETS["options"] = [
    *[get(p) for p in ("/v1/models", "/v1/models/gpt-4", "/props", "/config")], get("/api-monitor"), get("/api/requests?id=x"),
    say("an alias", ["Ok." + END]), say("another name", [], model="other"), say("no name", ["Ok." + END], model=None),
    say("more than fits", [], max_tokens=200000), say("thinking to the budget", ["thinking and thinking about it " * 12, "Ok." + END], reasoning_effort=None, max_tokens=400),
    say("the same token over and over", ["ha" * 0 + " ha" * 30]),
    say("an environment block", ["Ok." + END], messages=[{"role": "system", "content": "Hi.\nHere is the environment you are running in:\n<env>\n  dir: /a\n</env>\nRest."}, U("go")]),
    say("an environment block, parts", ["Ok." + END], messages=[{"role": "system", "content": "<env>\na\n</env>"}, U([{"type": "text", "text": "go"}])]),
    ("Anthropic, thinking not asked for", "/v1/messages", {"model": "my-model", "max_tokens": 50, "messages": [U("go")]}, ["Ok." + END]),
    ("Anthropic, thinking asked for", "/v1/messages", {"model": "my-model", "max_tokens": 50, "thinking": {"type": "enabled", "budget_tokens": 2000}, "messages": [U("go")]}, ["Hm.\n</think>\n\nOk." + END]),
    ("Anthropic, an environment block", "/v1/messages", {"model": "my-model", "max_tokens": 50, "system": "<env>\na\n</env>\nx", "messages": [U("go")]}, ["Ok." + END]),
    *[get("/v1/models", h) for h in ({"Host": "friend.example"}, {"Host": "friend.example:8080"}, {"Origin": "http://good.example"}, {"Origin": "http://cors.example"}, EVIL)],
    get("/v1/models", {"X-Method": "OPTIONS", "Origin": "http://cors.example"}),
    *[(f"a chat from {o}", CHAT, {**SAY, "model": "my-model", "stream": False}, ["Ok." + END] * ok, {"Origin": o}) for o, ok in (("http://good.example", 1), ("http://cors.example", 1), ("http://evil.example", 0))],
    get("/api/requests", name="shape: the monitored requests"),
]
AUTH = lambda k: {"Authorization": "Bearer " + k}
SETS["keys"] = [
    *[get(p, h, f"{p} with {h}") for p in ("/health", "/", "/v1/models", "/props", "/status", "/slots", "/settings", "/config", "/mcp", "/tool-media/x", "/api/expert-heat", "/v1/images/files/x", "/nothing") for h in ({}, AUTH("k2"))],
    *[get(p, h, f"shape: {p} with {h}") for p in ("/metrics", "/v1/status", "/v1/telemetry") for h in ({}, AUTH("k1"), AUTH("t1"), {"x-api-key": "k2"}, {"x-api-key": "k1, k2"})],
    *[post(p, {}, h) for p in ("/settings", "/config", "/unload", "/v1/vram", "/v1/feed", "/nothing", "/slots/0?action=save", "/v1/messages", "/v1/responses") for h in ({}, AUTH("t1"))],
    *[(f"a chat with {h}", CHAT, {**SAY, "stream": False}, ["Ok." + END] * ok, h) for h, ok in (({}, 0), (AUTH("k1"), 1), (AUTH("k2"), 1), ({"x-api-key": "k1"}, 1), ({**AUTH("k1"), **EVIL}, 1), (AUTH("k"), 0))],
    get("/v1/models", {**AUTH("k1"), **EVIL}), get("/v1/models", {**AUTH("k1"), "Host": "evil.example"}), get("/v1/models", {"X-Method": "OPTIONS", **EVIL}),
]
SETS["lazy"] = [
    *[get(p) for p in ("/health", "/v1/models", "/props", "/slots", "/status")], get("/v1/status", name="shape: /v1/status"),
    say("the first request", ["Ok." + END]), get("/health", name="health when loaded"), get("/health", {"X-Wait": "6"}, "health after the idle time"),
    ("a Messages request loads it", "/v1/messages", {"max_tokens": 50, "messages": [U("go")], "stream": False, "thinking": {"type": "disabled"}}, ["Ok." + END]), get("/health", {"X-Wait": "6"}, "health after the idle time again"),
    ("a Responses request loads it", "/v1/responses", {"max_output_tokens": 50, "input": "go", "stream": False, "reasoning": {"effort": "none"}}, ["Ok." + END]),
]
SETS["queue"] = [(f"{n} before it: {p}", p, b, [SLOWLY], {"X-Behind": str(n)}) for n in (1, 2) for p, b in (
    (CHAT, SAY), ("/v1/messages", {"max_tokens": 50, "messages": [U("go")]}), ("/v1/responses", {"input": "go"}))]
