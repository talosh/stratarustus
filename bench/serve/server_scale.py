#!/usr/bin/env python3
"""The server's own cost per request on a long chat that already has a compaction record (the situation in use).

A history of N messages (about 75 MB at 28000 x 2.7 KB) is hashed by this script with the module under test, and a record
replacing the first N - T messages is written to --seamless-dir (before the server's first seamless request: it loads it
then). Requests: cold (first sight of the history), warm (the same body again), next (the history parsed anew plus a user message,
which is what the next turn of a tool loop is), and, with --base, the same next turn sent as a tail with `strata_base`. The engine is
upstream's mock (replies at once), so the wall time is the server: parse, hash, view, render, encode, answer.

    server_scale.py --url http://127.0.0.1:8099 --seamless-dir OUT/seamless --module /path/to/tools/seamless/server --out run.json
"""
import argparse, json, random, statistics, sys, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--seamless-dir", required=True)
ap.add_argument("--module", required=True, help="directory with seamless.py (hashes the history the way the server will)")
ap.add_argument("--terminal", default="/nvme/stratarustus-prod/terminal", help="the server's terminal dir: its openai_to_messages normalises the messages before they are hashed")
ap.add_argument("--messages", type=int, default=28000)
ap.add_argument("--msg-bytes", type=int, default=2700)
ap.add_argument("--tail", type=int, default=40, help="messages after the record's cut (the view is the memory plus these)")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--base", action="store_true")
ap.add_argument("--records-only", action="store_true", help="write the record and stop (a server that reads its records at start-up is started after this)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.module)
sys.path.insert(0, a.terminal + "/serve")
sys.path.insert(0, a.terminal)
import seamless as sc  # noqa: E402
from frontend import openai_to_messages  # noqa: E402

rng = random.Random(5)
alpha = "abcdefghij klmnop\n"
def blob(n):
    return "".join(rng.choices(alpha, k=n))

msgs = [{"role": "system", "content": "You are a careful assistant working in a shell."}]
for i in range(1, a.messages):
    r = i % 3
    if r == 1:
        msgs.append({"role": "user", "content": blob(a.msg_bytes)})
    elif r == 2:
        msgs.append({"role": "assistant", "content": blob(a.msg_bytes // 3), "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "sh", "arguments": json.dumps({"cmd": blob(200)})}}]})
    else:
        msgs.append({"role": "tool", "tool_call_id": f"c{i-1}", "content": blob(a.msg_bytes)})
# the tail starts at a user message
k = a.messages - a.tail
while msgs[k]["role"] != "user":
    k -= 1
server_side = openai_to_messages({"model": "x", "messages": msgs})[0]       # what the server hashes (tool arguments parsed, ...)
assert len(server_side) == len(msgs)
key = sc.prefix_hashes(server_side[:k])[-1]
memory = sc.MEMORY_INTRO + "## Objectives\n- port the parser\n## Facts\n" + "\n".join(f"- value {i}: {blob(40)}" for i in range(60)) + "\n## Identifiers\n- none\n## Decisions\n- none\n## Pending\n- go on"
rec = {"key": key, "k": k, "strip_to": 0, "replacement": [{"role": "system", "content": msgs[0]["content"]}, {"role": "user", "content": memory}],
       "created": time.time(), "n": 1, "memory_tokens": 3000, "shadow_tokens": 20000}
json.dump([rec], open(f"{a.seamless_dir}/records.json", "w"))
getattr(sc, "_CHAINS", []).clear()
if a.records_only:
    sys.exit(0)


def post(ms, base=None):
    body = {"model": "x", "messages": ms, "max_tokens": 4, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if base:
        body["strata_base"] = base
    t = time.perf_counter()
    raw = json.dumps(body).encode()
    t_enc = time.perf_counter() - t
    t = time.perf_counter()
    try:
        r = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", raw, {"Content-Type": "application/json", "X-Strata-Seamless": "1"}), timeout=900)
        j, hdr, code = json.loads(r.read()), r.headers.get("X-Strata-Seamless", ""), r.status
    except urllib.error.HTTPError as e:
        j, hdr, code = json.loads(e.read() or b"{}"), e.headers.get("X-Strata-Seamless", ""), e.code
    return time.perf_counter() - t, code, hdr, j, len(raw)


res = {"messages": a.messages, "k": k, "tail": a.tail}
dt, code, hdr, j, size = post(msgs)
res["cold_s"], res["body_mb"], res["code"], res["header"] = dt, size / 1e6, code, hdr[:120]
print(f"{a.messages} messages, body {size/1e6:.0f} MB, record cut at {k}: cold {dt:.2f} s [{code}] {hdr[:70]!r} prompt_tokens={j.get('usage', {}).get('prompt_tokens')}", flush=True)
ws, ns, bs = [], [], []
for i in range(a.reps):
    dt, code, hdr, j, size = post(msgs); ws.append(dt)
    nxt = json.loads(json.dumps(msgs)) + [{"role": "user", "content": f"next {i}"}]            # parsed anew, as the next request is
    dt, code, hdr, j, size = post(nxt); ns.append(dt)
    if a.base:
        dt, code, hdr, j, size = post(nxt[k:], {"key": key, "k": k}); bs.append(dt); res["base_code"], res["base_body_kb"] = code, size / 1e3
res["warm_s"], res["next_s"] = statistics.median(ws), statistics.median(ns)
print(f"warm {res['warm_s']:.2f} s   next-turn {res['next_s']:.2f} s", flush=True)
if bs:
    res["base_s"] = statistics.median(bs)
    print(f"next-turn as a tail with strata_base: {res['base_s']:.2f} s ({res['base_body_kb']:.0f} KB) [{res['base_code']}]", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
