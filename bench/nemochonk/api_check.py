#!/usr/bin/env python3
# NemoChonk through strata-api's HTTP: chat, thinking, tools, follow-ups, the other two APIs. api_check.py URL
import json, sys, time, urllib.request, urllib.error
U = sys.argv[1]; bad = 0
def check(what, ok, more=""):
    global bad; bad += not ok; print("  ok  " if ok else "  BAD ", what, "" if ok else str(more)[:700], flush=True)
def post(path, body, stream=False):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(r, timeout=120) as f:
            if not stream: return json.load(f)
            return [json.loads(l[5:]) for l in f.read().decode().split("\n") if l.startswith("data:") and "[DONE]" not in l]
    except urllib.error.HTTPError as e: return {"error": e.read().decode()}
def chat(**k):
    t = time.time(); k.setdefault("model", "nemochonk"); k.setdefault("temperature", 0); k.setdefault("max_tokens", 1500)
    r = post("/v1/chat/completions", k, k.get("stream", False))
    if k.get("stream"):
        m = {"content": "", "reasoning_content": "", "tool_calls": []}; f = None; u = None
        for e in r if isinstance(r, list) else [r]:
            u = e.get("usage") or u
            for c in e.get("choices", []):
                f = c.get("finish_reason") or f; d = c["delta"]
                for x in ("content", "reasoning_content"): m[x] += d.get(x) or ""
                for c in d.get("tool_calls") or []:
                    if c.get("id"): m["tool_calls"].append({"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": ""}})
                    m["tool_calls"][c["index"]]["function"]["arguments"] += c["function"].get("arguments") or ""
        r = {"choices": [{"message": m, "finish_reason": f}], "usage": u or {}}
    if "choices" not in r: print(r); return {}, None, {}
    c = r["choices"][0]; m = c["message"]
    print(f"[{time.time() - t:5.2f} s, {r['usage'].get('prompt_tokens')} -> {r['usage'].get('completion_tokens')}, {c['finish_reason']}] think {len(m.get('reasoning_content') or '')}: {(m.get('content') or '')[:150]!r} {[(x['function']['name'], x['function']['arguments']) for x in m.get('tool_calls') or []]}", flush=True)
    m["_c"] = c
    return m, c["finish_reason"], r["usage"]
TAGS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>", "[INST]", "\U0010ff09", "\U0010ff22", "\U0010ff23")
clean = lambda m: not any(t in (m.get("content") or "") + (m.get("reasoning_content") or "") for t in TAGS)
U1 = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
m, f, _ = chat(messages=U1); check("thinks, then answers", f == "stop" and "391" in m["content"] and m.get("reasoning_content") and clean(m), m)
s, f, _ = chat(messages=U1, stream=True, stream_options={"include_usage": True}); check("streamed: the same", (s["content"], s["reasoning_content"]) == (m["content"], m["reasoning_content"]), s)
for e in ("none", "low", "max"):
    m, f, u = chat(messages=U1, reasoning_effort=e); check(f"effort {e}", f == "stop" and "391" in m["content"] and clean(m) and (e != "none" or not m.get("reasoning_content")), m)
m, f, _ = chat(messages=[{"role": "system", "content": "You answer in French."}, {"role": "user", "content": "How is the weather usually in Bergen? One sentence."}]); check("system prompt", clean(m) and any(w in m["content"].lower() for w in (" est ", " le ", " à ", " il ")), m)
T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
     {"type": "function", "function": {"name": "write_file", "description": "Write a text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
Q = [{"role": "user", "content": "What's the weather in Oslo and in Rome right now? Use the tool for both."}]
a, f, _ = chat(messages=Q, tools=T); names = [(c["function"]["name"], json.loads(c["function"]["arguments"]).get("city")) for c in a.get("tool_calls") or []]
check("calls tools", f == "tool_calls" and names and all(n == "get_weather" for n, _ in names) and clean(a), a)
b, f, _ = chat(messages=Q, tools=T, stream=True); check("streamed calls: the same", [json.loads(c["function"]["arguments"]) for c in b["tool_calls"]] == [json.loads(c["function"]["arguments"]) for c in a["tool_calls"]], b)
turn = {k: a[k] for k in ("role", "content", "reasoning_content", "tool_calls") if a.get(k)}
R = [{"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"temp_c": 3 + 20 * i, "sky": "clear"})} for i, c in enumerate(a["tool_calls"])]
c, f, u = chat(messages=Q + [turn] + R, tools=T); check("reads the results", f in ("stop", "tool_calls") and clean(c) and ("3" in (c["content"] or "") or c.get("tool_calls")), c)
print("       cached:", u.get("prompt_tokens_details"))
m, f, _ = chat(messages=[{"role": "user", "content": "Write a Python file /tmp/x.py with a function that prints the literal strings \"[TOOL_CALLS]\", '</s>' and a tab-indented JSON example."}], tools=T, stream=True, max_tokens=4000)
w = json.loads(m["tool_calls"][0]["function"]["arguments"]) if m["tool_calls"] else {}; check("a file with the tags as text", w.get("path") == "/tmp/x.py" and "[TOOL_CALLS]" in w.get("content", "") and "</s>" in w.get("content", ""), m)
m, f, _ = chat(messages=[{"role": "user", "content": "Tell me a joke."}], tools=T, tool_choice={"type": "function", "function": {"name": "write_file"}}); check("a forced call", [c["function"]["name"] for c in m.get("tool_calls") or []] == ["write_file"] and f == "tool_calls", m)
m, f, _ = chat(messages=[{"role": "user", "content": "Count from 1 to 300, separated by spaces."}], reasoning_effort="none", max_tokens=40); check("cut off", f == "length", (f, m))
m, f, _ = chat(messages=U1, reasoning_effort="none", logprobs=True, top_logprobs=3); lp = m["_c"].get("logprobs"); check("log-probabilities", lp and "".join(x["token"] for x in lp["content"]) == m["content"], lp)
m, f, _ = chat(messages=[{"role": "user", "content": "List three primes as JSON."}], response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": {"type": "object", "properties": {"primes": {"type": "array", "items": {"type": "integer"}}}, "required": ["primes"]}}})
try: ok = len(json.loads(m["content"])["primes"]) == 3
except Exception: ok = False
check("a JSON schema", ok, m)
m, f, _ = chat(messages=U1 + [{"role": "assistant", "content": "The answer is"}], reasoning_effort="none"); check("goes on from a beginning", "391" in m["content"], m)
m, f, _ = chat(messages=[{"role": "user", "content": "Write two sentences about the sea."}], temperature=None, seed=7); check("drawn", f == "stop" and clean(m), m)
r = post("/v1/messages", {"model": "nemochonk", "max_tokens": 1500, "messages": Q, "tools": [{"name": "get_weather", "description": "Weather", "input_schema": T[0]["function"]["parameters"]}]}); check("Anthropic API", any(b["type"] == "tool_use" and "city" in b["input"] for b in r.get("content", [])), r)
r = post("/v1/responses", {"model": "nemochonk", "input": "What is 17 * 23? The number only.", "max_output_tokens": 1500}); check("Responses API", "391" in json.dumps(r.get("output", "")), r)
print("all good" if not bad else f"{bad} BAD"); sys.exit(bool(bad))
