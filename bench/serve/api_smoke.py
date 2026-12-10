#!/usr/bin/env python3
"""API smoke for the A2 front end: upstream serve/server.py driving `strata-wm --serve` (tools/serve.sh).

usage (the server must run the real engine with WM_SERVE_TRACE=ids, as config/serve/*.json.template sets):
  STRATA_WM_SERVE_DIR=... tools/serve.sh run python3 bench/serve/api_smoke.py --engine-log <serve dir>/logs/engine.log --out <dir>
then the greedy check's second half (the engine alone, under the GPU lock):
  flock <gpu.lock> python3 bench/serve/api_smoke.py --greedy-generate <dir> -- <strata-wm> <trunk.gguf> <ple.gguf>

Checks: /health, /v1/models; chat non-stream and stream; thinking on and off; a tool call round trip; a client that
disconnects mid-stream -> the engine ends the request (finish=cancel) and the next request runs; a second turn of the
same conversation resumes the engine state (RESUME); a prompt over the context -> a clean 400 and the engine still up;
a prompt that fills the context -> it stops at the end of the context; logprobs and logit_bias; and greedy
(temperature 0) through the API == `strata-wm generate` ids for the same prompt ids (second invocation).
Stdlib only. Exit 0 when every check passes."""
import argparse, http.client, json, os, re, socket, subprocess, sys, time, urllib.parse, urllib.request

results = []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return ok


def headers(url, json_body=False):
    result = {"Content-Type": "application/json"} if json_body else {}
    key = os.environ.get("SERVE_SMOKE_KEY")
    if key:
        if urllib.parse.urlparse(url).hostname not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("authenticated smoke tests require a loopback URL")
        result["Authorization"] = f"Bearer {key}"
    return result


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), headers(url, json_body=True))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers(url)), timeout=30) as r:
        return r.status, json.loads(r.read())


def stream(base, body, stop_after=None):
    """POST a streaming chat; returns (events, first_delta_s, total_s). stop_after=N: close the socket after N content
    or reasoning deltas (a client that goes away)."""
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    t0 = time.monotonic()
    c.connect()
    sock = c.sock                          # (the response takes the socket over: keep it to close it mid-answer)
    c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), headers(base, json_body=True))
    r = c.getresponse()
    if r.status != 200:
        return [{"status": r.status, "body": r.read().decode(errors="replace")}], None, time.monotonic() - t0
    events, first, deltas = [], None, 0
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            events.append("[DONE]")
            break
        ev = json.loads(data)
        events.append(ev)
        d = (ev.get("choices") or [{}])[0].get("delta") or {}
        if d.get("content") or d.get("reasoning_content"):
            deltas += 1
            if first is None:
                first = time.monotonic() - t0
            if stop_after and deltas >= stop_after:
                try:
                    sock.shutdown(socket.SHUT_RDWR)   # the client goes away mid-answer
                except OSError:
                    pass
                sock.close()
                r.close()
                break
    total = time.monotonic() - t0
    c.close()
    return events, first, total


def joined(events, key):
    return "".join(((e.get("choices") or [{}])[0].get("delta") or {}).get(key) or "" for e in events if isinstance(e, dict))


class EngineLog:
    def __init__(self, path):
        self.path = path
        self.mark()

    def mark(self):
        self.pos = os.path.getsize(self.path)

    def since(self):
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            return f.read().decode(errors="replace")

    def wait_for(self, pattern, timeout=60):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            m = re.findall(pattern, self.since(), re.M)
            if m:
                return m
            time.sleep(0.2)
        return []


def msg(text):
    return [{"role": "user", "content": text}]


def smoke(a):
    base = a.url.rstrip("/")
    api = base + "/v1/chat/completions"
    log = EngineLog(a.engine_log)
    os.makedirs(a.out, exist_ok=True)

    s, h = get(base + "/health")
    check("/health", s == 200 and h.get("loaded") is True, f"max_context {h.get('max_context')}")
    ctx = int(h.get("max_context") or 0)
    s, m = get(base + "/v1/models")
    model = (m.get("data") or [{}])[0].get("id")
    check("/v1/models", s == 200 and bool(model), model)

    # thinking off, non-stream, greedy: also the greedy check's prompt
    log.mark()
    body = {"messages": msg("Explain in two sentences why the sky is blue."), "max_tokens": 160, "temperature": 0, "presence_penalty": 0,
            "reasoning_effort": "none"}
    s, r = post(api, body)
    ch = (r.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content") or ""
    check("chat non-stream, thinking off", s == 200 and len(text) > 20 and not (ch["message"].get("reasoning_content")),
          f"{r.get('usage', {}).get('completion_tokens')} tokens, finish {ch.get('finish_reason')}: {text[:60]!r}")
    ids = log.wait_for(r"^\[serve\] ids prompt=([\d,]+) out=([\d,]*) finish=(\w+)$")
    if check("engine trace has the request's ids (WM_SERVE_TRACE=ids)", len(ids) == 1):
        p, o, fin = ids[-1]
        json.dump({"prompt": [int(x) for x in p.split(",")], "api_out": [int(x) for x in o.split(",") if x],
                   "finish": fin, "text": text}, open(os.path.join(a.out, "greedy_api.json"), "w"))

    # stream, the same request: same text (greedy)
    ev, first, tot = stream(base, body)
    st = joined(ev, "content")
    check("chat stream == non-stream (greedy)", ev and ev[-1] == "[DONE]" and st == text,
          f"TTFT {first and first * 1e3:.0f} ms, {len(ev)} events")

    # thinking on (stream): reasoning, then an answer
    ev, first, tot = stream(base, {"messages": msg("What is 12*13? Answer with the number."), "max_tokens": 600,
                                   "temperature": 0, "reasoning_effort": "high"})
    rs, ct = joined(ev, "reasoning_content"), joined(ev, "content")
    check("thinking on: reasoning_content then content", len(rs) > 0 and "156" in ct, f"{len(rs)} reasoning chars, content {ct.strip()[:40]!r}")
    s, r = post(api, {"messages": msg("What is 12*13? Answer with the number."), "max_tokens": 200, "temperature": 0,
                      "reasoning_effort": "none"})
    mm = (r.get("choices") or [{}])[0].get("message") or {}
    check("thinking off: no reasoning_content", s == 200 and not mm.get("reasoning_content") and "156" in (mm.get("content") or ""),
          repr((mm.get("content") or "")[:40]))

    # tool call round trip
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    m1 = msg("What is the weather in Paris right now? Use the tool.")
    s, r = post(api, {"messages": m1, "tools": tools, "max_tokens": 300, "temperature": 0, "reasoning_effort": "none"})
    ch = (r.get("choices") or [{}])[0]
    calls = (ch.get("message") or {}).get("tool_calls") or []
    args = {}
    try:
        args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    except (ValueError, KeyError):
        pass
    ok = check("tool call", s == 200 and ch.get("finish_reason") == "tool_calls" and calls and
               calls[0]["function"]["name"] == "get_weather" and "paris" in str(args.get("city", "")).lower(),
               f"{ch.get('finish_reason')} {calls[:1]}")
    if ok:
        m2 = m1 + [ch["message"], {"role": "tool", "tool_call_id": calls[0].get("id", "call_0"),
                                   "content": json.dumps({"city": "Paris", "temperature_c": 17, "sky": "light rain"})}]
        s, r = post(api, {"messages": m2, "tools": tools, "max_tokens": 300, "temperature": 0, "reasoning_effort": "none"})
        ans = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        check("tool result -> answer uses it", s == 200 and "17" in ans, repr(ans[:80]))

    # second turn of the same conversation (thinking off): the engine resumes (RESUME), the API reports cached tokens
    t1 = msg("Name one planet of the solar system. One word.")
    s, r = post(api, {"messages": t1, "max_tokens": 50, "temperature": 0, "reasoning_effort": "none"})
    a1 = (r.get("choices") or [{}])[0].get("message", {}).get("content", "")
    log.mark()
    s, r = post(api, {"messages": t1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "Another one."}],
                      "max_tokens": 50, "temperature": 0, "reasoning_effort": "none"})
    cached = (r.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    trace = log.wait_for(r"^\[serve\] GEN prompt (\d+) .* resident (\d+) common (\d+) -> (\w+)$")
    full = trace and trace[-1][3] == "resume"
    check("second turn resumes (RESUME)", s == 200 and cached > 0 and full,
          f"cached_tokens {cached}, engine {trace[-1] if trace else None}")

    # client disconnect mid-stream -> the engine ends the request (finish=cancel), then serves the next one
    log.mark()
    ev, first, tot = stream(base, {"messages": msg("Write a long story about a lighthouse keeper."), "max_tokens": 1500,
                                   "temperature": 0.7, "seed": 3, "reasoning_effort": "none"}, stop_after=10)
    fin = log.wait_for(r"^\[serve\] ids prompt=[\d,]+ out=([\d,]*) finish=(\w+)$", timeout=60)
    made = len(fin[-1][0].split(",")) if fin else None
    check("disconnect -> engine STOP (finish=cancel)", fin and fin[-1][1] == "cancel" and made < 200, f"{made} tokens made")
    t0 = time.monotonic()
    while True:
        s, r = post(api, {"messages": msg("Say OK."), "max_tokens": 10, "temperature": 0, "reasoning_effort": "none"})
        if s != 429 or time.monotonic() - t0 >= 10:
            break
        time.sleep(0.05)
    check("next request after the disconnect", s == 200, f"{(time.monotonic() - t0) * 1e3:.0f} ms")

    # over the context: a clean error, the engine stays up
    s, r = post(api, {"messages": msg("word " * (ctx + 200)), "max_tokens": 8})
    check("prompt over the context -> 400", s == 400 and "context" in json.dumps(r), str(r.get("error", {}).get("message", ""))[:100])
    # max_tokens over the room left: upstream shortens it to the room (fit_max_tokens) - the engine then decodes to
    # the context end; with no max_tokens the room is the limit too
    for name, words, mt in (("max_tokens over the room -> shortened", ctx // 2, 5000), ("no max_tokens, prompt near the context", ctx - 300, None)):
        b = {"messages": msg("word " * words + "\nIgnore the words above. Write a very long essay about rivers."),
             "temperature": 0, "reasoning_effort": "none"}
        if mt:
            b["max_tokens"] = mt
        s, r = post(api, b)
        u = r.get("usage") or {}
        fr = (r.get("choices") or [{}])[0].get("finish_reason")
        check(name, s == 200 and 0 < u.get("total_tokens", 0) <= ctx, f"{s} finish {fr} usage {u.get('prompt_tokens')}+{u.get('completion_tokens')} {str(r.get('error', ''))[:120]}")
    s, h = get(base + "/health")
    s2, r = post(api, {"messages": msg("Say OK."), "max_tokens": 10, "temperature": 0, "reasoning_effort": "none"})
    check("engine still up after the context errors", s == 200 and h.get("loaded") and s2 == 200)

    # logprobs and logit_bias
    s, r = post(api, {"messages": msg("Say yes."), "max_tokens": 6, "temperature": 0, "reasoning_effort": "none",
                      "logprobs": True, "top_logprobs": 3})
    lp = ((r.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    check("logprobs", s == 200 and lp and len(lp[0].get("top_logprobs", [])) == 3 and lp[0]["logprob"] <= 0,
          json.dumps(lp[:1])[:160])
    s, r = post(api, {"messages": msg("Say yes."), "max_tokens": 6, "temperature": 0, "reasoning_effort": "none"})
    plain = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    log.mark()
    s, _ = post(api, {"messages": msg("Say yes."), "max_tokens": 1, "temperature": 0, "reasoning_effort": "none"})
    first_id = log.wait_for(r"^\[serve\] ids prompt=[\d,]+ out=(\d+)")
    if first_id:
        s, r = post(api, {"messages": msg("Say yes."), "max_tokens": 6, "temperature": 0, "reasoning_effort": "none",
                          "logit_bias": {first_id[-1]: -100}})
        biased = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        check("logit_bias -100 bans the greedy first token", s == 200 and biased != plain, f"{plain!r} -> {biased!r}")
    else:
        check("logit_bias -100 bans the greedy first token", False, "no trace")

    json.dump(results, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
    bad = [x["check"] for x in results if not x["ok"]]
    print(f"\n{len(results) - len(bad)}/{len(results)} passed" + (f"; failed: {bad}" if bad else ""))
    return not bad


def greedy_generate(a, cmd):
    g = json.load(open(os.path.join(a.greedy_generate, "greedy_api.json")))
    n = len(g["api_out"])
    env = {**os.environ, "WM_Q8_PLANES": os.environ.get("WM_Q8_PLANES", "1"), "WM_GRAPH": os.environ.get("WM_GRAPH", "1")}
    out = subprocess.run([cmd[0], "generate", "--tokens", ",".join(map(str, g["prompt"])), "--max-new", str(n),
                          "--gpus", "0,1", "--tp", *cmd[1:]], env=env, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr[-2000:])
        return check("greedy API == generate", False, f"generate exit {out.returncode}")
    gen = [int(x) for x in out.stdout.strip().splitlines()[-1].split(",") if x]
    json.dump({**g, "generate": gen}, open(os.path.join(a.greedy_generate, "greedy_generate.json"), "w"))
    same = gen[:n] == g["api_out"]
    first = next((i for i in range(n) if gen[i] != g["api_out"][i]), None)
    return check("greedy API == generate", same, f"{n} tokens, prompt {len(g['prompt'])}" + ("" if same else f", first difference at {first}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--engine-log")
    ap.add_argument("--out", default="api-smoke-out")
    ap.add_argument("--greedy-generate", metavar="DIR")
    argv = sys.argv[1:]
    cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    if a.greedy_generate:
        sys.exit(0 if greedy_generate(a, cmd) else 1)
    if not a.engine_log:
        ap.error("--engine-log is needed")
    sys.exit(0 if smoke(a) else 1)


if __name__ == "__main__":
    main()
