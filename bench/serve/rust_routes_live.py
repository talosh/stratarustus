#!/usr/bin/env python3
"""The routes around the chat on a running server with the real engine: status, readings, live text (`/v1/feed`), unload, load, load on demand.
Writes each answer; `--against OTHER.json` compares the kinds of values with another run (the Python server's). The model is unloaded and loaded again."""
import argparse, json, sys, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--against")
a = ap.parse_args()


def call(path, body=None):
    r = urllib.request.Request(a.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        resp = urllib.request.urlopen(r, timeout=300)
    except urllib.error.HTTPError as e:
        resp = e
    text = resp.read().decode()
    try:
        v = json.loads(text)
    except ValueError:
        v = text[:200]
    return {"status": resp.getcode(), "s": round(time.time() - t, 3), "body": v}


ASK = {"messages": [{"role": "user", "content": "What is 17*23? Only the number."}], "max_tokens": 60, "temperature": 0, "reasoning_effort": "off"}
TEXT = "The gate opens at nine. Anna carries the blue lamp. " * 12
steps = [(p, p, None) for p in ("/health", "/v1/models", "/props", "/status", "/slots", "/v1/status", "/v1/telemetry", "/metrics", "/settings", "/config")]
steps += [("ask", "/v1/chat/completions", ASK)] + [("after " + p, p, None) for p in ("/status", "/slots", "/v1/status", "/v1/telemetry", "/metrics")]
steps += [("feed 1", "/v1/feed", {"messages": [{"role": "user", "content": TEXT}], "start": True, "reasoning_effort": "off"}), ("feed 2", "/v1/feed", {"messages": [{"role": "user", "content": TEXT * 2}], "reasoning_effort": "off"}),
          ("ask about it", "/v1/chat/completions", {**ASK, "messages": [{"role": "user", "content": TEXT * 2 + "\n\nWho carries the lamp? One word."}]}),
          ("unload", "/unload", {}), ("health unloaded", "/health", None), ("status unloaded", "/v1/status", None), ("ask, which loads", "/v1/chat/completions", ASK),
          ("unload again", "/unload", {}), ("load", "/load", {}), ("health loaded", "/health", None)]
got = {}
for name, path, body in steps:
    got[name] = call(path, body)
    if name == "unload":
        time.sleep(3)
json.dump(got, open(a.out, "w"), indent=1, ensure_ascii=False)
text = lambda n: got[n]["body"]["choices"][0]["message"]["content"] if got[n]["status"] == 200 else got[n]
for n in ("ask", "ask about it", "ask, which loads"):
    print(f"{n}: {text(n)!r} {got[n]['s']} s, cached {got[n]['body'].get('timings', {}).get('cache_n') if got[n]['status'] == 200 else ''}")
for n in ("feed 1", "feed 2", "unload", "health unloaded", "load", "health loaded"):
    print(f"{n}: {got[n]['status']} {json.dumps(got[n]['body'])[:160]} {got[n]['s']} s")


def shape(v):
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [shape(v[0])] if v else []
    return "number" if isinstance(v, (int, float)) and not isinstance(v, bool) else type(v).__name__


def differences(x, y, at):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted({*x, *y}):
            if k not in x or k not in y:
                yield f"{at}/{k}: only {'here' if k in x else 'there'}"
            else:
                yield from differences(x[k], y[k], f"{at}/{k}")
    elif isinstance(x, list) and isinstance(y, list) and x and y:
        yield from differences(x[0], y[0], at + "[]")
    elif x != y and [] not in (x, y):
        yield f"{at}: {x} here, {y} there"


if a.against:
    other = json.load(open(a.against))
    all_ = [d for n in got for d in ([f"{n}: status {got[n]['status']} here, {other[n]['status']} there"] if got[n]["status"] != other[n]["status"] else []) + list(differences(shape(got[n]["body"]), shape(other[n]["body"]), n))]
    print(f"{len(all_)} differences in kind")
    print("\n".join("  " + d for d in all_))
