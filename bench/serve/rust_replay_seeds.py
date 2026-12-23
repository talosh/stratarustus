#!/usr/bin/env python3
"""One recorded client request, replayed with fixed seeds on the Python server and on Rust builds (same engine): are the replies the same?

    python3 bench/serve/rust_replay_seeds.py --request final.json --out DIR --work SCRATCH --arms python,rust=BIN,rust=OLDBIN [--seeds 10] [--sessions 4]

Made for a client test that failed on sampled replies (the model called a tool where text was asked for): the same seed on the same prompt must
give the same reply whatever server is in front, so a difference is the server's and an equal rate is the model's. `Session <n>` in the system prompt
is varied, as the client's test does per run. Production is stopped if it runs, and restored.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rust_real_gate as g  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sessions", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    request = json.loads(Path(a.request).read_text())
    system = request["messages"][0]["content"]
    was_up = g.is_up("http://127.0.0.1:8080/health")
    rows = {}
    try:
        if was_up:
            g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
        for n, spec in enumerate(a.arms.split(",")):
            kind, _, binary = spec.partition("=")
            label = f"{n}-{kind}-{Path(binary).name}" if binary else f"{n}-{kind}"
            os.environ.pop("STRATA_API_BIN", None)
            if binary:
                os.environ["STRATA_API_BIN"] = binary
            if not g.wait_gpus_free(180):
                raise SystemExit("GPUs not free")
            arm = g.Arm(kind, Path(a.work) / label)
            try:
                g.log(f"{label}: started in {arm.start()} s")
                got = rows[label] = []
                for s in range(a.sessions):
                    head = dict(request["messages"][0], content=system.replace("Session 1798017880", f"Session {1798017880 + 7 * s}"))
                    for seed in range(-1, a.seeds):      # -1 warms the prompt, so that every counted reply starts from the same checkpoint
                        body = dict(request, messages=[head] + request["messages"][1:], stream=False, seed=max(seed, 0))
                        body.pop("stream_options", None)
                        status, _, raw = g.http("POST", arm.base + "/v1/chat/completions", body, timeout=300)
                        d = json.loads(raw)
                        if seed < 0:
                            continue
                        m = d["choices"][0]["message"] if status == 200 else {}
                        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
                        got.append({"session": s, "seed": seed, "status": status, "prompt": d.get("usage", {}).get("prompt_tokens"), "calls": calls, "text": m.get("content")})
            finally:
                arm.stop()
            g.log(f"{label}: {len(got)} replies, {sum(bool(r['calls']) for r in got)} with a tool call")
    finally:
        (out / "results.json").write_text(json.dumps(rows, indent=1))
        if was_up:
            g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"])
            print("production health:", g.wait_health("http://127.0.0.1:8080", 300))
    labels = list(rows)
    for other in labels[1:]:
        same = sum(x == y for x, y in zip(rows[labels[0]], rows[other]))
        print(f"{labels[0]} against {other}: {same}/{len(rows[other])} replies identical")


if __name__ == "__main__":
    main()
