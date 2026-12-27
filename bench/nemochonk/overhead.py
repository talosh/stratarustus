#!/usr/bin/env python3
"""What the HTTP server adds to the time to the first token: a chat that grows by a short question each turn. overhead.py RELAY_LOG [WORDS_OF_HISTORY] [TURNS]    PORT=8099
RELAY_LOG: lines "GEN time .." and "T time" of a relay between server and engine (time a request reached the engine, its first token left)"""
import http.client, json, os, re, sys, time
log, words, turns = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16000, int(sys.argv[3]) if len(sys.argv) > 3 else 8
W = "the river town keeps a small library where travellers leave maps letters and careful notes about weather roads bridges markets and boats".split()
text = " ".join(W[(i * 7 + i // 11) % len(W)] + ("." if i % 13 == 12 else "") for i in range(words))
msgs = [{"role": "system", "content": "Answer in one short sentence."}, {"role": "user", "content": "Read this and say what it is about.\n" + text}]; r = []
for k in range(turns + 1):
    at = os.path.getsize(log); c = http.client.HTTPConnection("127.0.0.1", int(os.environ.get("PORT", 8099)), timeout=200); body = json.dumps({"model": "nemochonk", "messages": msgs, "stream": True, "max_tokens": 24, "temperature": 0, "reasoning_effort": "none"})
    t = time.time(); c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}); f = c.getresponse(); first, out = None, ""
    if f.status != 200: raise SystemExit(f.read()[:400])
    for l in f:
        if not l.startswith(b"data: {"): continue
        d = (json.loads(l[6:]).get("choices") or [{}])[0].get("delta", {}); x = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
        if x and first is None: first = 1e3 * (time.time() - t)
        out += d.get("content") or ""
    time.sleep(.3); fh = open(log, errors="replace"); fh.seek(at); e = re.findall(r"^(GEN|T) ([\d.]+)", fh.read(), re.M)
    if k and len(e) > 1 and first:
        g, z = 1e3 * (float(e[0][1]) - t), 1e3 * (float(e[1][1]) - t); r.append((g, z - g, first - z)); print("turn %d: at the engine after %.1f ms, first token %.0f ms later, first word %.1f ms behind that" % (k, *r[-1]), flush=True)
    msgs += [{"role": "assistant", "content": out or "It is about a town."}, {"role": "user", "content": "And what do travellers leave there, seen from another side, number %d?" % k}]
if r: print("median: %.1f ms to the engine, %.0f in it, %.1f to the first word" % tuple(sorted(x[i] for x in r)[len(r) // 2] for i in range(3)))
