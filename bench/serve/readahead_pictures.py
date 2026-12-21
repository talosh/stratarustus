#!/usr/bin/env python3
"""A conversation with a picture and a tool loop, opted in to seamless compaction with STRATA_SEAMLESS_PREWARM=1: how much
of the prompt each turn has to read again (the read-ahead and the request), and each request's time to first token.

    python3 bench/serve/readahead_pictures.py --url http://127.0.0.1:8097 --log <engine.log> --server-log <server.log> \
        --images <dir of make_vision_images.py> --out <dir> [--turns 8]

Each turn is one tool call written by this script and its result (~900 tokens); the model answers each request (the
answer is kept, as an agent would). Greedy, thinking off. From the engine log it takes every GEN line's decision and
reuse position; "read" is what the request had to read (prompt - reused).
"""
import argparse
import base64
import json
import random
import re
import time
import urllib.request
from pathlib import Path


def chat(url, body, headers):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    t0, ttft, text, usage = time.monotonic(), None, [], {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
    return "".join(text), ttft or (time.monotonic() - t0), time.monotonic() - t0, usage


def words(rng, n):
    w = ["ledger", "harbour", "kettle", "orbit", "meadow", "lantern", "copper", "violin", "tunnel", "saffron", "pillar",
         "glacier", "compass", "ember", "quarry", "willow"]
    return " ".join(rng.choice(w) + (".\n" if i % 19 == 18 else "") for i in range(n))


def gen_lines(log, start):
    with open(log, errors="replace") as f:
        f.seek(start)
        out = []
        for line in f:
            m = re.search(r"\[serve\] GEN prompt (\d+) max_new (\d+) .* resident (\d+) common (\d+) -> (\w+)\s*(\d*)", line)
            if m:
                p, mn, _, com, how, pos = m.groups()
                p, com = int(p), int(com)
                reused = int(pos) if pos else (com if how in ("resume", "adopt") else 0)
                out.append({"prompt": p, "max_new": int(mn), "how": how, "reused": reused, "read": p - reused})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8097")
    ap.add_argument("--log", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--system-words", type=int, default=9000)
    ap.add_argument("--wait", type=float, default=4.0, help="seconds between turns (the client running its tool)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5)
    img = Path(a.images) / "ocr.png"
    url = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
    tools = [{"type": "function", "function": {"name": "read_notes", "description": "Read one file of notes",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    msgs = [{"role": "system", "content": "You are an agent working with tools. Tool reference:\n" + words(rng, a.system_words)},
            {"role": "user", "content": [{"type": "text", "text": "Here is the invoice. Then read the files under /srv/notes."},
                                         {"type": "image_url", "image_url": {"url": url}}]}]
    base = {"tools": tools, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 40, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    rows = []
    for turn in range(1, a.turns + 1):
        cid = f"call_{turn:03d}"
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                  "function": {"name": "read_notes", "arguments": json.dumps({"path": f"/srv/notes/{turn}.txt"})}}]},
                 {"role": "tool", "tool_call_id": cid, "content": words(rng, 650)}]
        pos, spos = Path(a.log).stat().st_size, Path(a.server_log).stat().st_size
        text, ttft, wall, usage = chat(a.url, {**base, "messages": msgs}, {"X-Strata-Seamless": "1"})
        msgs.append({"role": "assistant", "content": text})
        time.sleep(a.wait)                                    # the read-ahead runs in this gap
        g = gen_lines(a.log, pos)
        with open(a.server_log, errors="replace") as f:
            f.seek(spos)
            ra = [l.strip() for l in f if "read ahead" in l]
        row = {"turn": turn, "ttft_s": round(ttft, 3), "prompt_tokens": usage.get("prompt_tokens"), "gen": g, "read_ahead": ra}
        rows.append(row)
        print(f"turn {turn}: ttft {ttft:.2f} s prompt {usage.get('prompt_tokens')} "
              + " | ".join(f"{'ahead' if x['max_new'] == 0 else 'req'} {x['how']} read {x['read']}" for x in g), flush=True)
    req = [x for r in rows for x in r["gen"] if x["max_new"] > 0]
    ahead = [x for r in rows for x in r["gen"] if x["max_new"] == 0]
    summary = {"turns": len(rows),
               "request_tokens_read_after_turn_1": sum(x["read"] for r in rows[1:] for x in r["gen"] if x["max_new"] > 0),
               "read_ahead_tokens_read": sum(x["read"] for x in ahead),
               "ttft_after_turn_1_mean_s": round(sum(r["ttft_s"] for r in rows[1:]) / max(1, len(rows) - 1), 3)}
    (out / "rows.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
