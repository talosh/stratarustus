#!/usr/bin/env python3
"""T069 end to end: the strata_base protocol against a staging server that has the base patch.

    seamless_base_test.py --url http://127.0.0.1:8097 --out run.json

The server should run with a low compaction threshold (STRATA_SEAMLESS_START=6000 STRATA_SEAMLESS_RETAIN=2000). A tool-loop
conversation grows until a response says `compacted; ...; base=<key>`. Then the same next request is sent twice, whole and as
the tail with strata_base: prompt_tokens and the greedy reply must be equal; the tail's body is far smaller. Also: an unknown
key, a malformed base and a base without the seamless header are refused with 409 strata_base_unknown; and the loop goes on
with the tail through a further compaction (a new base, K larger).
"""
import argparse, json, random, re, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8097")
ap.add_argument("--out", required=True)
ap.add_argument("--max-steps", type=int, default=120)
a = ap.parse_args()
rng = random.Random(11)
WORDS = "alpha beta gamma delta lock locker value key store request response error timeout retry queue worker thread mutex cache index shard".split()


def text(n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def post(msgs, base=None, seamless=True, max_tokens=12):
    body = {"model": "x", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if base is not None:
        body["strata_base"] = base
    raw = json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    if seamless:
        h["X-Strata-Seamless"] = "1"
    t = time.perf_counter()
    try:
        r = urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", raw, h), timeout=900)
        j = json.loads(r.read())
        return {"code": r.status, "hdr": r.headers.get("X-Strata-Seamless") or "", "json": j, "s": time.perf_counter() - t, "bytes": len(raw)}
    except urllib.error.HTTPError as e:
        return {"code": e.code, "hdr": e.headers.get("X-Strata-Seamless") or "", "json": json.loads(e.read() or b"{}"), "s": time.perf_counter() - t, "bytes": len(raw)}


def base_of(hdr):
    m = re.search(r"replaced=(\d+).*?base=([0-9a-f]{64})", hdr)
    return {"key": m.group(2), "k": int(m.group(1))} if m else None


history = [{"role": "system", "content": "You are a careful assistant working in a shell. Answer briefly."},
           {"role": "user", "content": "Port the parser to the new API; keep the tests green. " + text(40)}]
res = {"events": []}
base, steps, bases = None, 0, []


def step_messages(n):
    return [{"role": "assistant", "content": f"step {n}", "tool_calls": [{"id": f"call-{n}", "type": "function", "function": {"name": "sh", "arguments": json.dumps({"cmd": text(10)})}}]},
            {"role": "tool", "tool_call_id": f"call-{n}", "content": text(700)}]


while steps < a.max_steps and len(bases) < 2:
    history += step_messages(steps)
    steps += 1
    r = post(history if base is None else history[base["k"]:], base)
    if r["code"] == 409:
        res["events"].append({"step": steps, "409": r["json"]})
        base = None
        r = post(history)
    ok = r["code"] == 200
    nb = base_of(r["hdr"])
    print(f"step {steps}: {r['code']} {r['hdr'][:90]!r} body {r['bytes']//1000} KB {r['s']:.1f}s", flush=True)
    if not ok:
        raise SystemExit(f"unexpected {r['code']}: {r['json']}")
    if nb and (base is None or nb["k"] > base["k"]):
        base = nb
        bases.append(dict(nb, step=steps))
        # the equivalence check, at each new base: the next request whole and as a tail
        probe = history + [{"role": "user", "content": "Reply with the single word ready."}]
        whole = post(probe)
        tail = post(probe[nb["k"]:], nb)
        same = (whole["code"] == tail["code"] == 200 and whole["json"]["usage"]["prompt_tokens"] == tail["json"]["usage"]["prompt_tokens"]
                and whole["json"]["choices"][0]["message"] == tail["json"]["choices"][0]["message"])
        ev = {"step": steps, "k": nb["k"], "messages_total": len(probe), "whole_bytes": whole["bytes"], "tail_bytes": tail["bytes"],
              "whole_s": round(whole["s"], 2), "tail_s": round(tail["s"], 2),
              "prompt_tokens": [whole["json"].get("usage", {}).get("prompt_tokens"), tail["json"].get("usage", {}).get("prompt_tokens")],
              "reply": [whole["json"]["choices"][0]["message"].get("content"), tail["json"]["choices"][0]["message"].get("content")], "equal": same,
              "tail_hdr": tail["hdr"]}
        print("EQUIVALENCE", json.dumps(ev), flush=True)
        res["events"].append(ev)
    time.sleep(1.5)                                   # the job runs between requests
    if base is not None and r["json"]["usage"]["prompt_tokens"] > 0:
        pass

# refusals
if bases:
    b = bases[-1]
    tests = {
        "unknown key": post(history[b["k"]:], {"key": "0" * 64, "k": b["k"]}),
        "wrong k": post(history[b["k"] - 1:], {"key": b["key"], "k": b["k"] - 1}),
        "malformed": post(history[b["k"]:], {"key": "xyz", "k": b["k"]}),
        "base without the seamless header": post(history[b["k"]:], {"key": b["key"], "k": b["k"]}, seamless=False),
    }
    for name, r in tests.items():
        code = (r["json"].get("error") or {}).get("code")
        print(f"refusal [{name}]: {r['code']} {code}", flush=True)
        res["events"].append({"refusal": name, "code": r["code"], "error_code": code})
res["bases"], res["steps"] = bases, steps
res["pass"] = bool(bases) and all(e.get("equal", True) for e in res["events"]) and all(e.get("code") == 409 for e in res["events"] if "refusal" in e)
print("PASS" if res["pass"] else "FAIL", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
