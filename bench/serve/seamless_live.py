#!/usr/bin/env python3
"""Seamless compaction through the real API (serve/seamless.py in the server): one long opted-in conversation.

Each turn adds a document chunk and a question; facts are planted early. The test runs until `--compactions`
background compactions have finished (GET /v1/seamless), plus two turns, then asks for the planted facts.
Per turn: the prompt size the server reports, time to first token, reply time, and the compaction state.

    python3 bench/serve/seamless_live.py --url http://127.0.0.1:8080 --out runs/seamless-live
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

FACTS = [
    ("The code for the blue storage room is 7351.", "What is the code for the blue storage room?", "7351"),
    ("Mira's cat is called Biscuit and is eleven years old.", "What is Mira's cat called?", "biscuit"),
    ("We agreed to ship the build on Thursday, not Friday, because the printer arrives Friday.", "Which day did we agree to ship the build?", "thursday"),
    ("The backup server's address is 10.4.7.19, port 2201.", "What port does the backup server use?", "2201"),
    ("The rehearsal moved to the green hall on the fourth floor.", "Where did the rehearsal move to?", "green"),
    ("Oleg prefers his reports as plain text, never as PDF.", "In which format does Oleg want his reports?", "plain"),
]


def post(url, body, key, stream=True, timeout=900):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-Strata-Seamless": "1",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    t0 = time.monotonic()
    first, text, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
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
                if piece and first is None:
                    first = time.monotonic() - t0
                text.append(piece)
    return "".join(text), usage, first, time.monotonic() - t0


def status(url):
    with urllib.request.urlopen(url + "/v1/seamless", timeout=10) as r:
        return json.loads(r.read())


def engine_lines(log, since):
    with open(log, "rb") as f:
        f.seek(since)
        return f.read().decode("utf-8", "replace"), f.tell()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="runs/seamless-live")
    ap.add_argument("--log", default="/nvme/stratarustus-prod/logs/engine.log")
    ap.add_argument("--compactions", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--chunk-chars", type=int, default=14000)
    ap.add_argument("--pause", type=float, default=6.0, help="seconds between turns (the user reading, typing)")
    ap.add_argument("--max-tokens", type=int, default=160)
    a = ap.parse_args()
    key = os.environ.get("STRATA_API_KEY", "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    corpus = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in
                         sorted((root / "docs").rglob("*.md")) + [root / "README.md"] if p.is_file())
    corpus = re.sub(r"\n{3,}", "\n\n", corpus)
    msgs = [{"role": "system", "content": "You are a helpful assistant in a long working session. Answer briefly."}]
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    rows, done_at, pos = [], None, 0
    log_pos = Path(a.log).stat().st_size
    f = open(out / "turns.jsonl", "w")
    s0 = status(a.url)
    base_done = s0.get("compactions", 0) if s0.get("started", True) else 0
    for turn in range(a.max_turns):
        chunk = corpus[pos:pos + a.chunk_chars]
        pos = (pos + a.chunk_chars) % max(1, len(corpus) - a.chunk_chars)
        fact = FACTS[turn][0] + " Please remember this. " if turn < len(FACTS) else ""
        user = f"{fact}Here is the next part of the notes:\n\n{chunk}\n\nIn one or two sentences: what is this part about?"
        msgs.append({"role": "user", "content": user})
        st_before = status(a.url)
        try:
            text, usage, ttft, wall = post(a.url, {"messages": msgs, "max_tokens": a.max_tokens, "stream": True,
                                                   "stream_options": {"include_usage": True}, "temperature": 0.7, **kw}, key)
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", "replace")[:300]
            print(f"turn {turn:2d}: REFUSED {e.code}: {err}", flush=True)
            rows.append({"turn": turn, "refused": e.code, "error": err})
            f.write(json.dumps(rows[-1]) + "\n")
            msgs.pop()
            break
        msgs.append({"role": "assistant", "content": text})
        lines, log_pos = engine_lines(a.log, log_pos)
        gen = [l for l in lines.splitlines() if "[serve] GEN prompt" in l]
        how = gen[-1].rsplit("-> ", 1)[-1] if gen else "?"
        st = status(a.url)
        job = st.get("job") or {}
        row = {"turn": turn, "messages": len(msgs), "prompt_tokens": usage.get("prompt_tokens"), "ttft_s": round(ttft or -1, 2),
               "wall_s": round(wall, 2), "engine": how, "rewritten": st.get("rewritten"), "compactions": st.get("compactions"),
               "failed": st.get("failed"), "job": job.get("state"), "job_s": job.get("s"),
               "bg": [l.strip()[:140] for l in lines.splitlines() if l.startswith("[bg]") and ("job" in l or "adopt" in l)][-4:]}
        rows.append(row)
        f.write(json.dumps(row) + "\n")
        f.flush()
        print(f"turn {turn:2d}: prompt {row['prompt_tokens']:>6} ttft {row['ttft_s']:5.2f}s wall {row['wall_s']:5.1f}s "
              f"engine {how:<12} job {row['job'] or '-':<11} done {row['compactions']} failed {row['failed']}", flush=True)
        if st.get("compactions", 0) - base_done >= a.compactions and done_at is None:
            done_at = turn
        if done_at is not None and turn >= done_at + 2:
            break
        # the user reads and types: the engine is idle, background work runs at full speed
        t_end = time.monotonic() + a.pause
        while time.monotonic() < t_end:
            time.sleep(0.5)
        while (status(a.url).get("job") or {}).get("state") in ("PLANNED",) and time.monotonic() - t_end < 5:
            time.sleep(0.5)
    # recall of the planted facts (all of them were in the summarised part by now)
    recall = []
    for _, q, want in FACTS:
        msgs.append({"role": "user", "content": q + " Answer with the exact detail only."})
        text, usage, ttft, wall = post(a.url, {"messages": msgs, "max_tokens": 60, "stream": True, "temperature": 0.0,
                                               "stream_options": {"include_usage": True}, **kw}, key)
        msgs.append({"role": "assistant", "content": text})
        ok = want in text.lower()
        recall.append({"q": q, "a": text.strip()[:120], "ok": ok, "prompt_tokens": usage.get("prompt_tokens"), "ttft_s": round(ttft or -1, 2)})
        print(f"recall: {'OK  ' if ok else 'MISS'} {q} -> {text.strip()[:80]!r}", flush=True)
    st = status(a.url)
    refused = [r for r in rows if r.get("refused")]
    rows = [r for r in rows if not r.get("refused")]
    gen_ttft = [r["ttft_s"] for r in rows]
    summary = {"turns": len(rows), "compactions": st.get("compactions", 0) - base_done, "failed": st.get("failed"),
               "rewritten": st.get("rewritten"), "refused": len(refused), "max_prompt_tokens": max(r["prompt_tokens"] or 0 for r in rows),
               "ttft_median_s": sorted(gen_ttft)[len(gen_ttft) // 2], "ttft_max_s": max(gen_ttft),
               "adopted_turns": [r["turn"] for r in rows if r["engine"] == "adopt"],
               "recall": f"{sum(r['ok'] for r in recall)}/{len(recall)}", "recall_detail": recall, "status": st}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("recall_detail",)}, indent=1))


if __name__ == "__main__":
    main()
