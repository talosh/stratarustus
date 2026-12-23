#!/usr/bin/env python3
"""Soak of the production server with seamless compaction (serve/seamless.py): hours of one opted-in conversation that
compacts again and again, beside other clients' traffic, with recall checks and resource sampling.

    python3 bench/serve/seamless_soak.py --hours 2 --out runs/seamless-soak

- main: one conversation with `X-Strata-Seamless: 1`; each turn adds a ~1.2K-token chunk of notes and asks about it
  (thinking off; every 7th turn thinking on). A fact with a random code is planted every 6th turn.
- recall: after each compaction (the response header says `compacted; replaced=N`), one planted fact that is now
  only in the memory is asked (oldest-first rotation), answered from the memory or not.
- other: every ~90 s a request without the header (short chat, a tool call, a cancelled stream).
- embeddings: a client on the embedding port every ~10 s.
- sampler: every 30 s per-card memory, engine and server RSS, engine pid, /v1/seamless.

With `--task` the main conversation is one user message and then only tool calls and their results (an agent at work):
it can be compacted only in the middle of the task. After each compaction, in a side request that is not kept, it is
asked for a fact that is now only in the memory and for the output path from the user's message.
"""
import argparse
import base64
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

LOCK = threading.Lock()


def now():
    return time.strftime("%H:%M:%S")


def http(url, body=None, headers=None, timeout=900, stream=False, cancel_after=None):
    """-> (status, text, usage, ttft, wall, header) for a chat request; a JSON body otherwise."""
    h = {"Content-Type": "application/json", **(headers or {})}
    if os.environ.get("SOAK_API_KEY"):                      # a server that wants a key (the Rust one always does)
        h.setdefault("Authorization", "Bearer " + os.environ["SOAK_API_KEY"])
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=h)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            hdr = r.headers.get("X-Strata-Seamless")
            if not stream:
                return r.status, json.loads(r.read()), None, None, time.monotonic() - t0, hdr
            first, text, usage, n = None, [], {}, 0
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        n += 1
                        if first is None:
                            first = time.monotonic() - t0
                        text.append(piece)
                if cancel_after and n >= cancel_after:
                    break                                   # the client leaves
            return r.status, "".join(text), usage, first, time.monotonic() - t0, hdr
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:400], None, None, time.monotonic() - t0, None
    except Exception as e:                                  # transport
        return -1, f"{type(e).__name__}: {e}", None, None, time.monotonic() - t0, None


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def put(self, **row):
        row = {"t": round(time.time(), 2), **row}
        with LOCK:
            self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.f.flush()


def engine_pid():
    for p in subprocess.run(["pgrep", "-f", "bin/strata-wm --serve"], capture_output=True, text=True).stdout.split():
        try:
            if os.readlink(f"/proc/{p}/exe").endswith("strata-wm"):
                return int(p)
        except OSError:
            pass
    return None


def rss_mb(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:"):
                return int(l.split()[1]) // 1024
    except OSError:
        return None


def sampler(a, log, stop):
    while not stop.is_set():
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        ep = engine_pid()
        sp = None
        for pattern in ("serve/server.py --engine strata", "strata-api 127.0.0.1:"):        # the Python server, or the Rust one
            for p in subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split():
                sp = int(p)
        try:
            with urllib.request.urlopen(a.url + "/v1/seamless", timeout=10) as r:
                st = json.loads(r.read())
        except Exception as e:
            st = {"error": str(e)}
        log.put(kind="sample", gpu_mib=[int(x) for x in mem], engine_pid=ep, engine_rss=rss_mb(ep) if ep else None,
                server_rss=rss_mb(sp) if sp else None, seamless={k: st.get(k) for k in ("records", "compactions", "failed", "rewritten", "job", "error")})
        stop.wait(30)


def embedder(a, log, stop):
    i = 0
    while not stop.is_set():
        i += 1
        st, body, *_ = http(f"http://127.0.0.1:{a.embed_port}/v1/embeddings",
                            {"input": f"soak sentence {i} about lanterns and rivers", "model": "bge-small-en-v1.5"}, timeout=60)
        ok = st == 200 and isinstance(body, dict) and len(body.get("data", [{}])[0].get("embedding", [])) == 384
        if not ok:
            log.put(kind="embed", status=st, error=str(body)[:200])
        stop.wait(10)


def other(a, log, rng):
    k = rng.choice(["chat", "tool", "cancel"])
    url = a.url + "/v1/chat/completions"
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    if k == "chat":
        st, text, usage, ttft, wall, hdr = http(url, {"messages": [{"role": "user", "content": f"Name a colour and a number ({rng.randint(1, 999)})."}],
                                                     "max_tokens": 40, "stream": True, **off}, stream=True)
        ok = st == 200 and bool(text.strip())
    elif k == "tool":
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        st, body, _, _, wall, hdr = http(url, {"messages": [{"role": "user", "content": "What's the weather in Lviv? Use the tool."}],
                                               "tools": tools, "max_tokens": 200, **off}, timeout=300)
        calls = body["choices"][0]["message"].get("tool_calls") if st == 200 and isinstance(body, dict) else None
        ok = bool(calls) and "get_weather" in json.dumps(calls)
        text, ttft = json.dumps(calls)[:120] if calls else str(body)[:120], None
    else:
        st, text, usage, ttft, wall, hdr = http(url, {"messages": [{"role": "user", "content": "Count slowly from one to fifty in words."}],
                                                     "max_tokens": 300, "stream": True, **off}, stream=True, cancel_after=5)
        ok = st == 200
    log.put(kind="other", sub=k, status=st, ok=ok, ttft_s=round(ttft, 2) if ttft else None, wall_s=round(wall, 2),
            seamless_header=hdr, text=None if ok else str(text)[:200])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--embed-port", type=int, default=8095)
    ap.add_argument("--out", default="runs/seamless-soak")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--chunk-chars", type=int, default=5000)
    ap.add_argument("--pause", type=float, default=4.0)
    ap.add_argument("--other-every-s", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--task", action="store_true", help="one user message, then tool calls only")
    ap.add_argument("--think", action="store_true", help="with --task: thinking on, and every scripted reply carries a "
                    "thought that the client sends back (as chatus does; the server keeps the newest ones)")
    ap.add_argument("--docs-only", action="store_true", help="filler from docs/**/*.md only: a fact spliced into the middle of source code reads "
                    "as an injected instruction and the model refuses to confirm it (seen on the Rust-server soak of 2026-12-23)")
    ap.add_argument("--picture", help="with --task: a picture file sent with the task message and in every 8th tool result")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    log = Log(out / "soak.jsonl")
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "docs").rglob("*.md")) + ([] if a.docs_only else sorted((root / "crates").rglob("*.rs")))
    corpus = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files if p.is_file())
    corpus = re.sub(r"\n{3,}", "\n\n", corpus)
    stop = threading.Event()
    threading.Thread(target=sampler, args=(a, log, stop), daemon=True).start()
    threading.Thread(target=embedder, args=(a, log, stop), daemon=True).start()
    if a.task:
        task_main(a, log, rng, corpus)
        stop.set()
        return summarize(out)

    msgs = [{"role": "system", "content": "You are a helpful assistant in a very long working session. Answer briefly."}]
    facts = []                    # (message index, question, answer)
    asked = 0
    replaced_seen = 0
    pos = rng.randrange(len(corpus))
    end = time.monotonic() + a.hours * 3600
    next_other = time.monotonic() + a.other_every_s
    turn = 0
    url = a.url + "/v1/chat/completions"
    hdrs = {"X-Strata-Seamless": "1"}
    print(f"{now()} soak for {a.hours} h -> {out}", flush=True)
    while time.monotonic() < end:
        turn += 1
        if pos + a.chunk_chars > len(corpus):
            pos = 0
        chunk = corpus[pos:pos + a.chunk_chars]
        pos += a.chunk_chars
        fact = ""
        if turn % 6 == 1:
            code = rng.randint(1000, 9999)
            n = len(facts) + 1
            fact = f"Note {n}: the code for locker {n} is {code}. Please remember this. "
            facts.append((len(msgs), f"What is the code for locker {n}?", str(code)))
        think = turn % 7 == 0
        user = f"{fact}Here are the next notes:\n\n{chunk}\n\nIn one or two sentences: what are these notes about?"
        msgs.append({"role": "user", "content": user})
        kw = {"chat_template_kwargs": {"enable_thinking": bool(think)}}
        st, text, usage, ttft, wall, hdr = http(url, {"messages": msgs, "max_tokens": 700 if think else 160, "stream": True,
                                                     "stream_options": {"include_usage": True}, "temperature": 0.7, **kw},
                                                headers=hdrs, stream=True)
        if st != 200:
            msgs.pop()
            log.put(kind="main", turn=turn, status=st, error=str(text)[:300], messages=len(msgs))
            print(f"{now()} turn {turn}: status {st}: {str(text)[:160]}", flush=True)
            if st == 400 and "context" in str(text):            # as a client would: start a new conversation
                msgs = msgs[:1]
                facts, replaced_seen = [], 0
            time.sleep(5)
            continue
        msgs.append({"role": "assistant", "content": text})
        m = re.search(r"replaced=(\d+)", hdr or "")
        replaced = int(m.group(1)) if m else 0
        log.put(kind="main", turn=turn, status=st, prompt_tokens=(usage or {}).get("prompt_tokens"), ttft_s=round(ttft or -1, 2),
                wall_s=round(wall, 2), think=think, messages=len(msgs), seamless_header=hdr, empty=not text.strip())
        if replaced > replaced_seen:
            replaced_seen = replaced
            gone = [f for f in facts if f[0] < replaced]           # only in the memory now
            if gone:
                f = gone[asked % len(gone)]
                asked += 1
                msgs.append({"role": "user", "content": f[1] + " Answer with the code only."})
                st2, t2, u2, ttft2, w2, h2 = http(url, {"messages": msgs, "max_tokens": 30, "stream": True, "temperature": 0.0,
                                                       "stream_options": {"include_usage": True},
                                                       "chat_template_kwargs": {"enable_thinking": False}}, headers=hdrs, stream=True)
                if st2 == 200:
                    msgs.append({"role": "assistant", "content": t2})
                else:
                    msgs.pop()
                ok = st2 == 200 and f[2] in (t2 or "")
                age = sum(1 for g in facts if g[0] < replaced) - facts.index(f)   # how many facts newer than it are compacted too
                log.put(kind="recall", turn=turn, fact=facts.index(f) + 1, age=age, ok=ok, answer=str(t2)[:60], status=st2,
                        replaced=replaced, prompt_tokens=(u2 or {}).get("prompt_tokens"))
                print(f"{now()} turn {turn}: compacted (replaced {replaced}), prompt {(usage or {}).get('prompt_tokens')}: "
                      f"recall locker {facts.index(f) + 1} {'OK' if ok else 'MISS ' + repr(str(t2)[:40])}", flush=True)
                if not ok:   # the whole request, to replay against another build
                    with open(os.path.join(a.out, f"miss-{turn}.json"), "w") as fh:
                        json.dump({"status": st2, "answer": t2, "header": h2, "messages": msgs[:-1] if st2 == 200 else msgs}, fh)
        if time.monotonic() >= next_other:
            other(a, log, rng)
            next_other = time.monotonic() + a.other_every_s * rng.uniform(0.7, 1.3)
        time.sleep(a.pause * rng.uniform(0.5, 1.5))
    stop.set()
    summarize(out)


def task_main(a, log, rng, corpus):
    """One prompt, then tool calls only. The calls are written by this script, so every run does the same work; the
    model answers every request (briefly; the answer is dropped)."""
    target = f"/srv/reports/audit-{rng.randint(10000, 99999)}.md"
    tools = [{"type": "function", "function": {"name": "read_notes", "description": "Read one file of the notes",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    msgs = [{"role": "system", "content": "You are an agent working through a long task with tools."},
            {"role": "user", "content": f"Read all the files under /srv/notes one by one and keep track of every locker code you see. "
                                        f"When everything is read, the report goes to {target}. Don't stop to ask me anything."}]
    url, hdrs = a.url + "/v1/chat/completions", {"X-Strata-Seamless": "1"}
    pic = None
    if a.picture:
        data = base64.b64encode(Path(a.picture).read_bytes()).decode()
        pic = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
        msgs[1] = {"role": "user", "content": [{"type": "text", "text": msgs[1]["content"]}, pic]}
    base = {"tools": tools, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(getattr(a, "think", False))}}
    facts, asked, replaced_seen, turn = [], 0, 0, 0
    pos = rng.randrange(len(corpus))
    end = time.monotonic() + a.hours * 3600
    next_other = time.monotonic() + a.other_every_s
    print(f"{now()} one task, tool calls only, for {a.hours} h -> {a.out}", flush=True)
    while time.monotonic() < end:
        turn += 1
        if pos + a.chunk_chars > len(corpus):
            pos = 0
        body = corpus[pos:pos + a.chunk_chars]
        pos += a.chunk_chars
        path = f"/srv/notes/part-{turn:04d}.txt"
        if turn % 6 == 1:
            n, code = len(facts) + 1, rng.randint(1000, 9999)
            body = f"IMPORTANT: the code for locker {n} is {code}.\n\n{body}"
            facts.append((len(msgs), f"the code for locker {n}", str(code)))
        cid = f"call_{turn:05d}"
        reply = {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                 "function": {"name": "read_notes", "arguments": json.dumps({"path": path})}}]}
        if getattr(a, "think", False):                   # a thought of ~150 tokens, different every turn
            reply["reasoning_content"] = (f"Step {turn}. I have read {turn - 1} parts so far and noted {len(facts)} locker codes. "
                                          + corpus[(pos * 7) % max(1, len(corpus) - 700):][:600]
                                          + f" Next I read {path} and keep going until every part is read.")
        msgs += [reply,
                 {"role": "tool", "tool_call_id": cid,
                  "content": [{"type": "text", "text": body}, pic] if pic and turn % 8 == 4 else body}]
        st, text, usage, ttft, wall, hdr = http(url, {"messages": msgs, "max_tokens": 200 if getattr(a, "think", False) else 120,
                                                      "temperature": 0.7, **base},
                                                headers=hdrs, stream=True)
        log.put(kind="main", turn=turn, status=st, prompt_tokens=(usage or {}).get("prompt_tokens"), ttft_s=round(ttft or -1, 2),
                wall_s=round(wall, 2), think=False, messages=len(msgs), seamless_header=hdr, empty=False,
                **({} if st == 200 else {"error": str(text)[:300]}))
        if st != 200:
            print(f"{now()} turn {turn}: status {st}: {str(text)[:200]}", flush=True)
            del msgs[-2:]
            time.sleep(5)
            continue
        m = re.search(r"replaced=(\d+)", hdr or "")
        replaced = int(m.group(1)) if m else 0
        if replaced > replaced_seen:
            replaced_seen = replaced
            gone = [f for f in facts if f[0] < replaced]
            checks = [("task", "the path the report goes to", target)]
            if gone:
                f = gone[asked % len(gone)]
                asked += 1
                checks.append((facts.index(f) + 1, f[1], f[2]))
            for fact, what, want in checks:
                q = msgs + [{"role": "user", "content": f"Pause for a moment, no tool calls. What is {what}? Answer with that only."}]
                st2, t2, u2, _, _, _ = http(url, {"messages": q, "max_tokens": 60, **base, "temperature": 0.0}, headers=hdrs, stream=True)
                ok = st2 == 200 and want in (t2 or "")
                is_task = fact == "task"
                age = 0 if is_task else len(gone) - fact + 1
                log.put(kind="task-recall" if is_task else "recall", turn=turn, fact=fact, age=age, ok=ok, answer=str(t2)[:100],
                        status=st2, replaced=replaced, prompt_tokens=(u2 or {}).get("prompt_tokens"))
                print(f"{now()} turn {turn}: compacted (replaced {replaced}), prompt {(usage or {}).get('prompt_tokens')}: "
                      f"{'the task' if is_task else f'locker {fact}'} {'OK' if ok else 'MISS ' + repr(str(t2)[:80])}", flush=True)
        if time.monotonic() >= next_other:
            other(a, log, rng)
            next_other = time.monotonic() + a.other_every_s * rng.uniform(0.7, 1.3)
        time.sleep(a.pause * rng.uniform(0.5, 1.5))


def summarize(out: Path):
    rows = [json.loads(l) for l in open(out / "soak.jsonl")]
    main = [r for r in rows if r["kind"] == "main"]
    ok = [r for r in main if r["status"] == 200]
    tt = sorted(r["ttft_s"] for r in ok if r["ttft_s"] >= 0)
    q = lambda p: tt[min(len(tt) - 1, int(p * len(tt)))] if tt else None
    switch = [r for r in ok if (r.get("seamless_header") or "").startswith("compacted")]
    rec = [r for r in rows if r["kind"] == "recall"]
    oth = [r for r in rows if r["kind"] == "other"]
    task = [r for r in rows if r["kind"] == "task-recall"]
    smp = [r for r in rows if r["kind"] == "sample"]
    pids = sorted({r["engine_pid"] for r in smp if r.get("engine_pid")})
    def avg(rs, f):
        v = [f(r) for r in rs if f(r) is not None]
        return round(sum(v) / len(v)) if v else None
    head, tail = smp[:20], smp[-20:]
    s = {
        "main_turns": len(main), "main_ok": len(ok), "main_failed": [{"turn": r["turn"], "status": r["status"], "error": r.get("error")} for r in main if r["status"] != 200],
        "empty_replies": sum(1 for r in ok if r.get("empty")),
        "ttft_p50_s": q(0.5), "ttft_p95_s": q(0.95), "ttft_p99_s": q(0.99), "ttft_max_s": tt[-1] if tt else None,
        "max_prompt_tokens": max((r.get("prompt_tokens") or 0) for r in ok) if ok else None,
        "task_recall": f"{sum(r['ok'] for r in task)}/{len(task)}",
        "recall": f"{sum(r['ok'] for r in rec)}/{len(rec)}", "recall_by_age": {}, "other": f"{sum(r['ok'] for r in oth)}/{len(oth)}",
        "other_failed": [r for r in oth if not r["ok"]][:5],
        "embed_failures": sum(1 for r in rows if r["kind"] == "embed"),
        "engine_pids": pids, "seamless_end": smp[-1]["seamless"] if smp else None,
        "gpu_mib_first10min": [avg(head, lambda r, i=i: r["gpu_mib"][i] if len(r["gpu_mib"]) > i else None) for i in (0, 1)],
        "gpu_mib_last10min": [avg(tail, lambda r, i=i: r["gpu_mib"][i] if len(r["gpu_mib"]) > i else None) for i in (0, 1)],
        "engine_rss_mb_first_last": [avg(head, lambda r: r.get("engine_rss")), avg(tail, lambda r: r.get("engine_rss"))],
        "server_rss_mb_first_last": [avg(head, lambda r: r.get("server_rss")), avg(tail, lambda r: r.get("server_rss"))],
    }
    for r in rec:
        b = "1-2" if r["age"] <= 2 else "3-5" if r["age"] <= 5 else "6+"
        o = s["recall_by_age"].setdefault(b, [0, 0])
        o[0] += r["ok"]
        o[1] += 1
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main()
