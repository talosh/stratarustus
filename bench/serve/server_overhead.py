#!/usr/bin/env python3
"""How long does the server take to prepare a request, before the engine is involved?

A request whose prompt plus max_tokens exceeds the context is refused after the server has rendered the chat template and
tokenized the prompt (and, with seamless opted in, hashed the history), but before any engine work. Its wall time is the
server's own preparation cost. The same request is sent for histories of growing size (messages of tool-result-like text),
each size twice (cold: new text; warm: same text, so the prompt cache applies) and once more with one message appended
(what a real next turn looks like).

    server_overhead.py --url http://127.0.0.1:8097 --out run.json [--seamless] [--sizes 20000,50000,100000]

Sizes are approximate prompt tokens (4 characters per token of mixed prose and JSON).
"""
import argparse, json, random, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8097")
ap.add_argument("--out", required=True)
ap.add_argument("--seamless", action="store_true", help="send X-Strata-Seamless: 1 (the compaction module hashes the history)")
ap.add_argument("--sizes", default="10000,30000,60000,100000")
ap.add_argument("--tools", type=int, default=20, help="tool definitions in the request")
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

rng = random.Random(7)
WORDS = [w for w in ("alpha beta gamma delta lock locker value key store request response error timeout retry queue worker "
                     "thread mutex cache index shard replica commit branch merge deploy rollback config schema column table").split()]


def text(n_tokens: int) -> str:
    out, n = [], 0
    while n < n_tokens * 4:
        if rng.random() < 0.3:
            s = json.dumps({"id": rng.randrange(10**6), "name": rng.choice(WORDS), "v": [rng.random() for _ in range(4)], "ok": rng.random() < .5})
        else:
            s = " ".join(rng.choice(WORDS) for _ in range(rng.randrange(8, 30))) + "."
        out.append(s); n += len(s)
    return "\n".join(out)


def history(n_tokens: int) -> list:
    msgs, per = [{"role": "system", "content": "You are a careful assistant. " + text(1500)}], 700
    for i in range(max(1, n_tokens // (3 * per))):
        msgs.append({"role": "user", "content": f"step {i}: " + text(per // 4)})
        msgs.append({"role": "assistant", "content": text(per // 4), "tool_calls": [{"id": f"c{i}", "type": "function",
                     "function": {"name": "run", "arguments": json.dumps({"cmd": text(40)})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": text(per // 2)})
    return msgs


TOOLS = [{"type": "function", "function": {"name": f"tool{i}", "description": text(60), "parameters": {"type": "object",
          "properties": {"a": {"type": "string", "description": text(25)}, "b": {"type": "integer"}}, "required": ["a"]}}}
         for i in range(a.tools)]


def post(msgs, max_tokens):
    body = json.dumps({"model": "x", "messages": msgs, "tools": TOOLS, "max_tokens": max_tokens, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    h = {"Content-Type": "application/json"}
    if a.seamless:
        h["X-Strata-Seamless"] = "1"
    t = time.perf_counter()
    try:
        r = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", body, h), timeout=600)
        code, txt = r.status, r.read()[:200]
    except urllib.error.HTTPError as e:
        code, txt = e.code, e.read()[:200]
    return time.perf_counter() - t, code, txt.decode("utf-8", "replace"), len(body)


res = []
base = post([{"role": "user", "content": "hi"}], 1_000_000)
print("tiny request, refused:", f"{base[0]*1e3:.0f} ms", base[1], base[2][:100])
res.append({"what": "tiny", "ms": base[0] * 1e3, "code": base[1]})
for n in map(int, a.sizes.split(",")):
    msgs = history(n)
    row = {"tokens_approx": n, "messages": len(msgs)}
    for kind in ("cold", "warm", "next"):
        ts = []
        for _ in range(a.reps if kind != "cold" else 1):
            m = msgs if kind != "next" else msgs + [{"role": "user", "content": "and now? " + str(rng.random())}]
            dt, code, txt, size = post(m, 1_000_000)
            ts.append(dt * 1e3)
        row[kind + "_ms"] = sorted(ts)[len(ts) // 2]
        row["body_kb"] = size // 1000
        row["code"], row["reply"] = code, txt[:120]
    print(f"{n:>7} tok ({row['messages']} msgs, {row['body_kb']} KB): cold {row['cold_ms']:.0f} ms  warm {row['warm_ms']:.0f} ms  next-turn {row['next_ms']:.0f} ms  [{row['code']}]", flush=True)
    res.append(row)
json.dump({"seamless": a.seamless, "rows": res}, open(a.out, "w"), indent=1)
