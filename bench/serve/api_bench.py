#!/usr/bin/env python3
"""TTFT and decode t/s through the API (A2 task 4): upstream serve/server.py + `strata-wm --serve` (tools/serve.sh).

usage: STRATA_WM_SERVE_DIR=... tools/serve.sh run python3 bench/serve/api_bench.py --out bench/runs/<id> [--reps 3]

Cases (thinking on, effort high, as production's config):
  short, code   production's bench.py prompts and max_tokens verbatim (strata-sweep bench.py CASES), salted per request
  doc1k         ~1K tokens of this repo's docs + a summary question, max_tokens 192 (fits the 2048 context)
Modes: greedy (temperature 0, seed 1: production's bench settings) and sampled (temperature 0.6, top_p 0.95, top_k 20,
seed 1: Qwen's thinking-mode settings).  Each (case, mode, rep) is sent twice: non-stream (the server's `timings`:
prompt_ms, predicted_per_second, as production's bench reads them) and stream (client TTFT = first content or
reasoning delta; client decode t/s = tokens after the first / time after the first).  The order of cases and modes
rotates per rep.  Writes <out>/results.jsonl (one record per request), <out>/summary.json, <out>/config.json."""
import argparse, http.client, json, os, statistics, subprocess, time, urllib.parse, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = {
    "short": (lambda s: f"[run {s}] Explain how a hash table finds a value, including collisions and one small example.", 256),
    "code": (lambda s: f"[run {s}] Write a Python function that parses an nginx access log line into a dataclass, with type "
                       f"hints, a docstring and three pytest tests. Code only.", 384),
}
DOC = "".join(open(os.path.join(REPO, p), encoding="utf-8").read() for p in ("docs/MVP_PLAN.md",))[:4200]
CASES["doc1k"] = (lambda s: f"[run {s}]\n{DOC}\n\nSummarise the main points of the material above in five bullet points.", 192)
MODES = {
    "greedy": {"temperature": 0, "seed": 1},
    "sampled": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 1},
}


def nonstream(base, body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    wall = time.monotonic() - t0
    tm, u = d.get("timings") or {}, d.get("usage") or {}
    return {"wall_s": round(wall, 3), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"), "prefill_tps": tm.get("prompt_per_second"),
            "decode_tps": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
            "finish": (d.get("choices") or [{}])[0].get("finish_reason")}


def stream(base, body):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    t0 = time.monotonic()
    c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}),
              {"content-type": "application/json"})
    r = c.getresponse()
    first, last, usage, deltas = None, None, {}, 0
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        usage = ev.get("usage") or usage
        d = (ev.get("choices") or [{}])[0].get("delta") or {}
        if d.get("content") or d.get("reasoning_content"):
            now = time.monotonic() - t0
            first = now if first is None else first
            last = now
            deltas += 1
    c.close()
    n = usage.get("completion_tokens")
    return {"ttft_ms": round(first * 1e3, 1) if first is not None else None,
            "client_decode_tps": round((n - 1) / (last - first), 2) if n and n > 1 and last and last > first else None,
            "completion_tokens": n, "prompt_tokens": usage.get("prompt_tokens"), "deltas": deltas,
            "wall_s": round(time.monotonic() - t0, 3)}


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 2) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--label", default="api")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/health") as r:
        health = json.loads(r.read())
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"what": "API TTFT / decode t/s (A2 task 4)", "commit": commit, "server": "upstream serve/server.py (pinned clone)",
               "engine": "strata-wm --serve", "engine_env": {"WM_Q8_PLANES": "1", "WM_GRAPH": "1", "WM_SERVE_TRACE": "ids"},
               "model": health.get("model"), "context": health.get("max_context"), "thinking": "on (effort high)",
               "cases": {k: {"max_tokens": v[1]} for k, v in CASES.items()}, "modes": MODES, "reps": a.reps,
               "gpus": subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,power.limit", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.strip().splitlines()},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    out = open(os.path.join(a.out, "results.jsonl"), "a")
    order = [(c, m) for c in CASES for m in MODES]
    # warm-up (not recorded): one full request per case and mode. A first run (a2-api-20261210, 2 short warm-ups) had
    # its whole first rep at 65-72 t/s against 85-110 after it
    for c, m in order:
        nonstream(base, {"messages": [{"role": "user", "content": CASES[c][0](f"{a.label}-warm-{c}-{m}")}], "max_tokens": CASES[c][1],
                         "reasoning_effort": "high", **MODES[m]})
    recs = []
    for rep in range(1, a.reps + 1):
        k = (rep - 1) % len(order)
        for c, m in order[k:] + order[:k]:
            for kind in ("nonstream", "stream"):
                msg = CASES[c][0](f"{a.label}-{c}-{m}-{kind}-{rep}")
                body = {"messages": [{"role": "user", "content": msg}], "max_tokens": CASES[c][1], "reasoning_effort": "high", **MODES[m]}
                rec = {"case": c, "mode": m, "kind": kind, "rep": rep, "t": time.time()}
                try:
                    rec.update(ok=True, **(nonstream(base, body) if kind == "nonstream" else stream(base, body)))
                except Exception as e:  # noqa: BLE001 - a failed request is a result
                    rec.update(ok=False, error=repr(e)[:300])
                out.write(json.dumps(rec) + "\n")
                out.flush()
                recs.append(rec)
                print(json.dumps(rec), flush=True)
    summ = {}
    for c in CASES:
        for m in MODES:
            ns = [r for r in recs if r["case"] == c and r["mode"] == m and r["kind"] == "nonstream" and r.get("ok")]
            st = [r for r in recs if r["case"] == c and r["mode"] == m and r["kind"] == "stream" and r.get("ok")]
            summ[f"{c}/{m}"] = {
                "n": len(ns) + len(st),
                "prompt_tokens": med([r["prompt_tokens"] for r in ns]),
                "completion_tokens": [r["completion_tokens"] for r in ns],
                "server_prompt_ms": med([r["prompt_ms"] for r in ns]),
                "server_prefill_tps": med([r["prefill_tps"] for r in ns]),
                "server_decode_tps": med([r["decode_tps"] for r in ns]),
                "server_decode_tps_all": [r["decode_tps"] for r in ns],
                "mtp_accept": med([r["draft_acc"] / r["draft_n"] for r in ns if r.get("draft_n")]),
                "client_ttft_ms": med([r["ttft_ms"] for r in st]),
                "client_decode_tps": med([r["client_decode_tps"] for r in st]),
                "client_decode_tps_all": [r["client_decode_tps"] for r in st],
            }
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


main()
