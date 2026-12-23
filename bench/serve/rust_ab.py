#!/usr/bin/env python3
"""G6: the Python server and the Rust server on the real engine, interleaved (ABBA), same requests, greedy.

    python3 bench/serve/rust_ab.py --out bench/runs/rust-server/g6/ab-1 --work SCRATCH [--order python,rust,rust,python] [--reps 3]

One engine can run at a time, so the arms take turns: each arm start-stops the server (the engine with it), runs the same workload, and
the order is ABBA so that a drift of the machine (clocks, temperature, page cache) lands on both. Production is stopped for the run and
restored at the end (`llama-ctl`, like rust_real_gate.py, whose arm launcher this uses).

The workload is what a chat client does with a long conversation: for each prompt size, a cold first turn (a salted document, so the
engine reads it all), then two follow-up turns that add a short question and the last answer (the engine has the prefix; the time before
the first token is then mostly the server's own: parse, render, tokenise, queue, the pipe). Each turn is sent as a stream; the client
measures the first token and the decode rate, and the server's own `timings` (the engine's prompt and decode milliseconds) are read
from the finish chunk, so the server's share of the first-token wait is `ttft - timings.prompt_ms`.
"""
import argparse
import json
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rust_real_gate as g  # noqa: E402

SIZES = {"8k": 32_000, "32k": 128_000, "64k": 256_000, "100k": 400_000}      # characters of document, about 4 per token


def stream_turn(base, messages, max_tokens=48):
    body = g.chat(messages, max_tokens=max_tokens, stream=True, stream_options={"include_usage": True}, **g.NO_THINK)
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    request.add_header("Authorization", "Bearer " + g.KEY)
    request.add_header("Content-Type", "application/json")
    started = time.time()
    first = last = None
    text, usage, timings, chunks = [], None, None, 0
    with g.OPENER.open(request, timeout=1800) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                continue
            event = json.loads(payload)
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    chunks += 1
                    now = time.time()
                    first = first or now
                    last = now
                    text.append(piece)
    ended = time.time()
    out = {"wall_s": round(ended - started, 4), "text": "".join(text), "chunks": chunks,
           "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
           "cached": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")}
    if first:
        out["ttft_s"] = round(first - started, 4)
        if chunks > 1 and last > first:
            out["client_tps"] = round((chunks - 1) / (last - first), 2)
    if timings:
        out["engine_prompt_ms"] = timings.get("prompt_ms")
        out["engine_decode_ms"] = timings.get("predicted_ms")
        out["engine_tps"] = timings.get("predicted_per_second")
        if first and timings.get("prompt_ms") is not None:
            out["server_wait_s"] = round(first - started - timings["prompt_ms"] / 1000.0, 4)
    return out


DOCUMENT = None                  # read once: the arms must send the same bytes, whatever happens to the repo's docs meanwhile


def workload(base, rep, tag):
    global DOCUMENT
    if DOCUMENT is None:
        DOCUMENT = g.long_text(max(SIZES.values()))
    document = DOCUMENT
    rows = []
    for size, chars in SIZES.items():
        salt = f"[ab rep {rep} size {size}] "
        head = salt + document[:chars]
        q1 = "\n\nQuestion: name the first file title above in one line."
        messages = [{"role": "user", "content": head + q1}]
        for turn in range(3):
            r = stream_turn(base, messages)
            r.update({"size": size, "turn": turn, "rep": rep})
            rows.append(r)
            g.log(f"[{tag}] rep {rep} {size} turn {turn}: ttft {r.get('ttft_s')} s, server share {r.get('server_wait_s')} s, "
                  f"prompt {r.get('prompt_tokens')} cached {r.get('cached')}, {r.get('client_tps')} t/s")
            messages = messages + [{"role": "assistant", "content": r["text"] or "ok"},
                                   {"role": "user", "content": f"Now answer in one word: question {turn + 2}, which file comes next?"}]
    return rows


def median(rows, key, **match):
    values = [r[key] for r in rows if key in r and r[key] is not None and all(r.get(k) == v for k, v in match.items())]
    return round(st.median(values), 4) if values else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--order", default="python,rust,rust,python")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--pictures", action="store_true", help="vision on in both arms (as production runs)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g.PICTURES = args.pictures
    workload(None, 0, "") if False else None
    global DOCUMENT
    DOCUMENT = g.long_text(max(SIZES.values()))
    was_up = g.http("GET", "http://127.0.0.1:8080/health", timeout=5)[0] == 200
    results = []
    try:
        if was_up:
            g.log("stopping production")
            g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
        if not g.wait_gpus_free(180):
            raise RuntimeError("GPUs not free after stopping production")
        for position, name in enumerate(args.order.split(",")):
            arm = g.Arm(name, Path(args.work) / f"{position}-{name}")
            try:
                began = arm.start()
                g.log(f"[{name}] healthy after {began} s")
                g.http("POST", arm.base + "/v1/chat/completions", g.chat([{"role": "user", "content": "Hi"}], max_tokens=4, **g.NO_THINK), timeout=600)
                rows = []
                for rep in range(args.reps):
                    rows += workload(arm.base, rep, f"{position}{name}")
                results.append({"arm": name, "position": position, "rows": rows})
            except Exception as error:
                results.append({"arm": name, "position": position, "error": repr(error)})
                g.log(f"[{name}] FAILED: {error!r}")
            finally:
                arm.stop()
            (out / "results.json").write_text(json.dumps(results, indent=1))
    finally:
        if was_up:
            g.log("restoring production")
            g.log(g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"]).stdout[-200:])
            g.log(f"production health: {g.wait_health('http://127.0.0.1:8080', 600)}")
    lines = [f"{'size':>5} {'turn':>4}  {'metric':<22}{'python':>10}{'rust':>10}"]
    for size in SIZES:
        for turn in range(3):
            for key, label in (("ttft_s", "first token (s)"), ("server_wait_s", "server share of it (s)"), ("client_tps", "decode t/s (client)"), ("engine_tps", "decode t/s (engine)")):
                cells = []
                for name in ("python", "rust"):
                    rows = [r for a in results if a["arm"] == name for r in a.get("rows", [])]
                    cells.append(median(rows, key, size=size, turn=turn))
                lines.append(f"{size:>5} {turn:>4}  {label:<22}{cells[0]!s:>10}{cells[1]!s:>10}")
    same = True
    for size in SIZES:
        texts = {name: [r["text"] for a in results if a["arm"] == name for r in a.get("rows", []) if r["size"] == size and r["turn"] == 0] for name in ("python", "rust")}
        same &= bool(texts["python"]) and set(texts["python"]) == set(texts["rust"])
    lines.append("")
    lines.append(f"first-turn answers identical between the arms: {same}")
    (out / "summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
