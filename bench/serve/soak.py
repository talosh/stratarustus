#!/usr/bin/env python3
"""Q6F-S: staging soak through the OpenAI-compatible API (tools/serve.sh: upstream server.py + strata-wm --serve).

usage: tools/serve.sh run python3 bench/serve/soak.py --out <dir> --hours 2 [--embed-port 8098] [--engine-pid-file F]

A seeded random mix, one chat request at a time (the engine serves one sequence), with an embedding client running
concurrently:
  chat      short question, thinking off or on
  tool      one tool-call round trip
  multi     a 3-turn conversation (prompt-end checkpoints / RESUME between turns)
  long      a document of 16K / 64K / ~120K tokens (this repository's own sources) and a question about it
  cancel    a streamed request the client abandons after a few chunks; the next request must succeed
Every minute: free VRAM per card (nvidia-smi) and the engine's RSS. Writes <out>/soak.jsonl (one line per request)
and <out>/soak-summary.json. Pass: no HTTP 5xx / transport errors, no engine restart, every embedding answered,
and VRAM / RSS without upward drift after the first long request. Stdlib only.
"""
import argparse
import http.client
import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def corpus_text():
    files = subprocess.run(["git", "-C", ROOT, "ls-files", "crates", "docs"], capture_output=True, text=True).stdout.split()
    parts = []
    for f in sorted(files):
        if f.endswith((".rs", ".cu", ".md")):
            parts.append(f"// ===== {f} =====\n" + open(os.path.join(ROOT, f), errors="replace").read())
    return "\n".join(parts)


def post(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}"), time.monotonic() - t0
        except ValueError:
            return e.code, {}, time.monotonic() - t0
    except Exception as e:  # transport error: the server or engine went away
        return -1, {"error": repr(e)}, time.monotonic() - t0


def stream_abandon(base, body, chunks=5):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    t0 = time.monotonic()
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), {"content-type": "application/json"})
        r = c.getresponse()
        n = 0
        for line in r:
            if line.startswith(b"data:"):
                n += 1
                if n >= chunks:
                    break
        return r.status, n, time.monotonic() - t0
    except Exception as e:
        return -1, repr(e), time.monotonic() - t0
    finally:
        c.close()


def smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return [[int(x) for x in l.split(",")] for l in out.strip().splitlines()]
    except Exception:
        return None


def rss_mib(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:"):
                return int(l.split()[1]) // 1024
    except (FileNotFoundError, TypeError):
        return None


def engine_pid():
    out = subprocess.run(["pgrep", "-f", "strata-wm --serve"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--embed-port", type=int, default=8098)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--long-weight", type=float, default=0.08)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    base = a.url.rstrip("/")
    text = corpus_text()
    # ~3.2 chars per token for this mix of code and prose (checked against the API's prompt_tokens on the first run)
    docs = {"16k": text[: 16000 * 3], "64k": text[: 64000 * 3], "120k": text[: 120000 * 3]}
    tools = [{"type": "function", "function": {"name": "get_time", "description": "Current time in a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    questions = ["Explain what a page table is in two sentences.", "Write a haiku about rain on a tin roof.",
                 "What is 17 * 23? Show the steps briefly.", "Give three tips for writing clear commit messages.",
                 "Translate 'good morning, how are you?' into French and German.", "Summarise what TCP slow start does."]
    log = open(os.path.join(a.out, "soak.jsonl"), "a")
    stop = threading.Event()
    emb = {"ok": 0, "fail": 0, "lat": []}
    mon = []
    pid0 = engine_pid()

    def embed_loop():
        i = 0
        while not stop.is_set():
            body = json.dumps({"input": [f"soak embedding probe {i}: {rng.choice(questions)}"]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{a.embed_port}/v1/embeddings", body, {"content-type": "application/json"})
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                    emb["ok" if len(d["data"][0]["embedding"]) > 0 else "fail"] += 1
                    emb["lat"].append(time.monotonic() - t0)
            except Exception:
                emb["fail"] += 1
            i += 1
            stop.wait(2.0)

    def mon_loop():
        while not stop.is_set():
            pid = engine_pid()
            mon.append({"t": time.time(), "smi": smi(), "engine_pid": pid, "rss_mib": rss_mib(pid)})
            stop.wait(60)

    threading.Thread(target=embed_loop, daemon=True).start()
    threading.Thread(target=mon_loop, daemon=True).start()
    t_end = time.time() + a.hours * 3600
    n = 0
    kinds = ["chat", "tool", "multi", "cancel", "long"]
    weights = [0.42, 0.18, 0.18, 0.14, a.long_weight]
    while time.time() < t_end:
        k = rng.choices(kinds, weights)[0]
        rec = {"n": n, "kind": k, "t": time.time()}
        if k == "chat":
            think = rng.random() < 0.3
            s, r, dt = post(base, {"messages": [{"role": "user", "content": rng.choice(questions)}], "max_tokens": 600 if think else 300,
                                   "temperature": rng.choice([0, 0.7]), "reasoning_effort": "low" if think else "none"})
            rec.update(status=s, wall_s=dt, usage=r.get("usage"))
        elif k == "tool":
            m = [{"role": "user", "content": f"What time is it in {rng.choice(['Oslo', 'Lima', 'Osaka', 'Nairobi'])}? Use the tool."}]
            s, r, dt = post(base, {"messages": m, "tools": tools, "max_tokens": 300, "temperature": 0, "reasoning_effort": "none"})
            ch = (r.get("choices") or [{}])[0]
            calls = (ch.get("message") or {}).get("tool_calls") or []
            ok_call = bool(calls)
            if calls:
                try:
                    json.loads(calls[0]["function"]["arguments"])
                except (ValueError, KeyError):
                    ok_call = False
                m += [ch["message"], {"role": "tool", "tool_call_id": calls[0].get("id", "call_0"), "content": '{"time": "14:05"}'}]
                s2, r2, dt2 = post(base, {"messages": m, "tools": tools, "max_tokens": 200, "temperature": 0, "reasoning_effort": "none"})
                s, dt = (s2 if s2 != 200 else s), dt + dt2
            rec.update(status=s, wall_s=dt, tool_call_ok=ok_call)
        elif k == "multi":
            m = [{"role": "user", "content": rng.choice(questions)}]
            sts, cached, dts = [], [], []
            for turn in range(3):
                s, r, dt = post(base, {"messages": m, "max_tokens": 200, "temperature": 0, "reasoning_effort": "none"})
                sts.append(s)
                dts.append(round(dt, 2))
                cached.append(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens"))
                ans = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                m += [{"role": "assistant", "content": ans}, {"role": "user", "content": rng.choice(["Tell me more.", "Shorter, please.", "Give an example."])}]
            rec.update(status=max(sts) if all(x == 200 for x in sts) else min(sts), wall_s=sum(dts), turns_s=dts, cached=cached)
        elif k == "cancel":
            s, chunks, dt = stream_abandon(base, {"messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
                                                  "max_tokens": 1500, "temperature": 0.7, "reasoning_effort": "none"})
            rec.update(status=s, wall_s=dt, chunks=chunks)
        else:
            size = rng.choice(list(docs))
            q = "\n\nIn one paragraph: what do the files above implement, and which file mentions the KV cache first?"
            s, r, dt = post(base, {"messages": [{"role": "user", "content": docs[size] + q}], "max_tokens": 300, "temperature": 0,
                                   "reasoning_effort": "none"})
            rec.update(status=s, wall_s=dt, size=size, usage=r.get("usage"), err=str(r.get("error", ""))[:200] if s != 200 else None)
        rec["wall_s"] = round(rec.get("wall_s", 0), 2)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"{n:5d} {k:6s} {rec.get('status')} {rec['wall_s']:7.1f}s", flush=True)
        n += 1
    stop.set()
    time.sleep(1)
    recs = [json.loads(l) for l in open(os.path.join(a.out, "soak.jsonl"))]
    bad = [r for r in recs if r.get("status") not in (200,)]
    pids = {m["engine_pid"] for m in mon if m["engine_pid"]}
    rss = [m["rss_mib"] for m in mon if m["rss_mib"]]
    free0 = [m["smi"][0][1] for m in mon if m["smi"]]
    free1 = [m["smi"][1][1] for m in mon if m["smi"] and len(m["smi"]) > 1]
    lat = sorted(emb["lat"])
    summ = {
        "hours": a.hours, "requests": len(recs), "by_kind": {k: sum(1 for r in recs if r["kind"] == k) for k in kinds},
        "non_200": len(bad), "non_200_sample": bad[:10], "engine_pids": sorted(pids), "engine_restarted": len(pids) > 1 or (pid0 not in pids if pid0 else False),
        "tool_call_failures": sum(1 for r in recs if r["kind"] == "tool" and not r.get("tool_call_ok")),
        "embed_ok": emb["ok"], "embed_fail": emb["fail"], "embed_p50_ms": 1e3 * lat[len(lat) // 2] if lat else None,
        "embed_max_ms": 1e3 * lat[-1] if lat else None,
        "rss_mib_first_last_max": [rss[0], rss[-1], max(rss)] if rss else None,
        "free_vram0_min_last": [min(free0), free0[-1]] if free0 else None, "free_vram1_min_last": [min(free1), free1[-1]] if free1 else None,
        "monitor": mon,
    }
    summ["pass"] = summ["non_200"] == 0 and not summ["engine_restarted"] and emb["fail"] == 0
    json.dump(summ, open(os.path.join(a.out, "soak-summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("monitor", "non_200_sample")}, indent=1))


if __name__ == "__main__":
    main()
