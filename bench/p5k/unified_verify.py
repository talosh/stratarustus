#!/usr/bin/env python3
"""A running server after the switch: unified_verify.py <url>; the API key in $KEY. Exits 1 when a check fails."""
import json
import os
import sys
import time
import urllib.request

url = sys.argv[1]
head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["KEY"]} if os.environ.get("KEY") else {})}
bad = 0


def call(path, body=None, timeout=300):
    r = urllib.request.Request(url + path, json.dumps(body).encode() if body is not None else None, head)
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read()), f.headers


def check(name, fn):
    global bad
    t = time.monotonic()
    try:
        ok, note = fn()
    except Exception as e:  # noqa: BLE001 (every failure is a line in the report)
        ok, note = False, f"{type(e).__name__}: {e}"
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {note} ({time.monotonic() - t:.1f} s)", flush=True)


def health():
    for _ in range(90):
        try:
            h, headers = call("/health", timeout=5)
            if h.get("loaded"):
                rust = "python" not in (headers.get("Server") or "").lower()
                return rust, f"context {h.get('max_context')}, the {'Rust' if rust else 'PYTHON'} server"
        except OSError:
            pass
        time.sleep(2)
    return False, "not ready after 180 s"


def text(think):
    d, _ = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                         "max_tokens": 2000, "chat_template_kwargs": {"enable_thinking": think}})
    said = d["choices"][0]["message"].get("content") or ""
    return "391" in said, repr(said[:60])


def tool():
    # the model itself declines about 1 of 40 of these at temperature 0.7 (same seed, same words on the old engine): three tries
    t = {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    for n in range(1, 4):
        d, _ = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Read the file /etc/hostname with the tool."}], "tools": [t],
                                             "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}})
        calls = d["choices"][0]["message"].get("tool_calls") or []
        if calls and json.loads(calls[0]["function"]["arguments"]).get("path") == "/etc/hostname":
            return True, f"{[c['function'] for c in calls]}"[:120] + (f" (try {n})" if n > 1 else "")
    return False, f"no right call in 3 tries; the last: {str(d['choices'][0]['message'])[:160]}"


def speed():
    d, _ = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Write 300 words about rivers."}], "max_tokens": 400,
                                         "chat_template_kwargs": {"enable_thinking": False}})
    t = d.get("timings") or {}
    return d["usage"]["completion_tokens"] > 100, f"{d['usage']['completion_tokens']} tokens, {t.get('predicted_per_second', 0):.0f} t/s"


check("health", health)
check("text", lambda: text(False))
check("thinking", lambda: text(True))
check("tool call", tool)
check("speed", speed)
check("metrics", lambda: (bool(call("/metrics")[0]), "read"))
sys.exit(bool(bad))
