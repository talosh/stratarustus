#!/usr/bin/env python3
"""Run a live Python/Rust Q6 parity and timing comparison on the shared machine."""
import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
CASES = {
    "prose": "Explain how a hash table resolves collisions, with one small example.",
    "code": "Write a Python function to group records by a named field, with two examples.",
    "unicode": "Explain the difference between café and cafe\u0301. Include 你好 and 🧪.",
}
TRACE = re.compile(r"^\[serve\] ids prompt=([\d,]+) out=([\d,]*) finish=(\w+)$", re.M)
SAMPLING = {"temperature": 0, "seed": 1, "top_k": 20, "top_p": 0.95, "min_p": 0,
            "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}


def preflight():
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True)
    cards = list(csv.reader(hardware.splitlines(), skipinitialspace=True))
    if cards != [["0", "Quadro P5000"], ["1", "Quadro P5000"]]:
        raise RuntimeError(f"expected two Quadro P5000s on GPU 0 and 1, got {cards}")
    status = subprocess.check_output(["llama-ctl", "status"], text=True)
    if not re.search(r"^server:\s+:8080 down\b", status, re.M):
        raise RuntimeError("llama-ctl did not report production down")
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if processes.strip():
        raise RuntimeError("GPU compute processes are active")
    return cards


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ready(proc, base, key, context):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"staging server exited with {proc.returncode}")
        try:
            with HTTP.open(base + "/health", timeout=2) as response:
                health = json.load(response)
            with HTTP.open(Request(base + "/v1/models", headers={"Authorization": f"Bearer {key}"}),
                           timeout=2) as response:
                models = json.load(response)["data"]
        except (URLError, TimeoutError):
            time.sleep(0.5)
            continue
        if health.get("loaded") and any(model["id"] == MODEL for model in models):
            if health.get("max_context") != context:
                raise RuntimeError(f"engine context differs from requested {context}")
            return
        time.sleep(0.5)
    raise RuntimeError("server did not become ready")


@contextmanager
def launch(args, frontend, raw, env, key):
    preflight()
    base = f"http://127.0.0.1:{args.port}"
    engine_args = ["--max-context", str(args.context), str(args.trunk), str(args.ple)]
    with tempfile.TemporaryDirectory(prefix="strata-api-stage-") as temp:
        home = Path(temp)
        run_env = {**env, "HOME": str(home), "XDG_CONFIG_HOME": str(home / "config"),
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                   "STRATA_KEEP_LEFTOVERS": "1", "STRATA_OOMD_ROOM": "0"}
        engine_log = raw / "engine.log"
        if frontend == "python":
            config = home / "server.json"
            write_json(config, {"exe": str(args.engine), "args": engine_args, "cwd": str(home),
                                "tokenizer": str(args.tokenizer), "model_name": MODEL,
                                "arch": "qwen4exp_q4_lite", "log": str(engine_log),
                                "port": args.port, "drafting": "off", "effort": "high",
                                "thinking": "on", "gpu": [0, 1], "open_browser": False})
            command = [str(args.python), "serve/server.py", "--host", "127.0.0.1", "--port",
                       str(args.port), "--no-api-key", "--engine", "strata", "--config", str(config)]
            workdir = args.terminal
        else:
            run_env.update(STRATA_API_KEY=key, STRATA_API_TOKENIZER=str(args.tokenizer))
            command = [str(args.native), f"127.0.0.1:{args.port}", MODEL, "--",
                       str(args.engine), "--serve", "--gpus", "0,1", *engine_args]
            workdir = home
        server_log = engine_log if frontend == "rust" else raw / "server.log"
        with server_log.open("wb") as log:
            proc = subprocess.Popen(command, cwd=workdir, env=run_env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                ready(proc, base, key, args.context)
                yield base, engine_log
            finally:
                # The child shares this private process group. Reap only processes started by this arm.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
                except ProcessLookupError:
                    proc.wait()
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()


def chat(base, key, text, event_log):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": text}],
               "reasoning_effort": "off", "max_tokens": 32, **SAMPLING,
               "stream": True, "stream_options": {"include_usage": True}}
    request = Request(base + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    start = time.monotonic()
    first = last = usage = finish = None
    answer = []
    ended = False
    with HTTP.open(request, timeout=600) as response, event_log.open("wb") as log:
        for line in response:
            now = time.monotonic()
            log.write(line)
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                ended = True
                break
            chunk = json.loads(event)
            if "error" in chunk:
                raise RuntimeError(f"stream error: {chunk['error']}")
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                content = choice.get("delta", {}).get("content")
                if content:
                    first = now if first is None else first
                    last = now
                    answer.append(content)
    if not (ended and usage and finish and answer):
        raise RuntimeError(f"incomplete response, see {event_log}")
    span = last - first
    rate = (usage["completion_tokens"] - 1) / span if span > 0 else None
    return {"ttft_s": first - start, "wall_s": time.monotonic() - start,
            "stream_span_s": span, "client_decode_tps": rate, "usage": usage,
            "finish": finish, "text": "".join(answer)}


def trace_since(path, offset):
    with path.open("rb") as log:
        log.seek(offset)
        matches = TRACE.findall(log.read().decode(errors="replace"))
    if len(matches) != 1:
        raise RuntimeError(f"expected a single engine trace, found {len(matches)} in {path}")
    prompt, output, finish = matches[0]
    return {"prompt": [int(i) for i in prompt.split(",")],
            "output": [int(i) for i in output.split(",") if i], "finish": finish}


def run(args, env):
    key = secrets.token_urlsafe(32)
    raw = args.out / "raw"
    raw.mkdir(parents=True)
    hardware = preflight()
    def digest(path):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    write_json(args.out / "config.json", {
        "frontend_sha256": digest(args.native), "engine_sha256": digest(args.engine),
        "pinned_terminal_revision": subprocess.check_output(
            ["git", "-C", str(args.terminal), "rev-parse", "HEAD"], text=True).strip(),
        "engine_files": {role: {"name": path.name, "size_bytes": path.stat().st_size}
                         for role, path in [("engine", args.engine), ("trunk", args.trunk), ("ple", args.ple),
                                            ("native", args.native)]},
        "gpus": hardware, "context": args.context, "model": MODEL, "sampling": SAMPLING,
        "env": {key: env[key] for key in ["CUDA_DEVICE_ORDER", "WM_Q8_PLANES", "WM_GRAPH",
                                        "WM_SERVE_TRACE", "WM_SPEC"]},
        "thinking": "off", "max_tokens": 32, "prompts": CASES, "reps": args.reps,
        "order": ["python", "rust", "rust", "python"],
    })
    with launch(args, "rust", raw, env, key) as (base, engine_log):
        subprocess.run([str(args.python), str(Path(__file__).with_name("api_smoke.py")),
                        "--url", base, "--engine-log", str(engine_log), "--out", str(raw / "smoke")],
                       check=True, env={**env, "SERVE_SMOKE_KEY": key})
    preflight()
    subprocess.run([str(args.python), str(Path(__file__).with_name("api_smoke.py")),
                    "--greedy-generate", str(raw / "smoke"), "--", str(args.engine), str(args.trunk), str(args.ple)],
                   check=True, env=env)
    records = []
    for rep in range(args.reps):
        seen = {}
        for arm, frontend in enumerate(("python", "rust", "rust", "python")):
            directory = raw / f"{rep}-{arm}-{frontend}"
            directory.mkdir()
            with launch(args, frontend, directory, env, key) as (base, engine_log):
                chat(base, key, "Warmup. Give a one-sentence definition of a compiler.", directory / "warm.sse")
                for name, prompt in CASES.items():
                    offset = engine_log.stat().st_size
                    result = chat(base, key, f"[{rep}:{name}] {prompt}", directory / f"{name}.sse")
                    trace = trace_since(engine_log, offset)
                    write_json(directory / f"{name}.ids.json", trace)
                    record = {"rep": rep, "arm": arm, "frontend": frontend, "case": name, **result}
                    comparable = {"trace": trace, "text": result["text"], "finish": result["finish"],
                                  "prompt_tokens": result["usage"]["prompt_tokens"],
                                  "completion_tokens": result["usage"]["completion_tokens"]}
                    baseline = seen.setdefault(name, comparable)
                    record["ids_match"] = baseline["trace"] == trace
                    record["api_output_matches"] = baseline == comparable
                    records.append(record)
                    with (raw / "results.jsonl").open("a", encoding="utf-8") as output:
                        print(json.dumps(record, ensure_ascii=False), file=output)
    parity = all(row["api_output_matches"] for row in records)
    summary = {"prompt_and_output_ids_match": all(row["ids_match"] for row in records),
               "api_output_matches": parity, "sample_count": len(records)}
    if parity:
        for metric in ("ttft_s", "client_decode_tps"):
            summary[f"median_{metric}"] = {}
            for frontend in ("python", "rust"):
                for case in CASES:
                    samples = [row[metric] for row in records if row["case"] == case
                               and row["frontend"] == frontend and row[metric] is not None]
                    if samples:
                        summary[f"median_{metric}"][f"{frontend}/{case}"] = statistics.median(samples)
    write_json(args.out / "summary.json", summary)
    return parity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("engine", "native", "python", "terminal", "trunk", "ple", "tokenizer", "gpu-lock", "out"):
        parser.add_argument(f"--{path}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--reps", type=int, default=2)
    args = parser.parse_args()
    if args.reps < 2 or args.context < 256 or not 1024 <= args.port <= 65535 or args.port == 8080:
        parser.error("require at least two repeats, context >= 256 and an unprivileged staging port other than 8080")
    if args.out.exists():
        parser.error("--out must be a new bench/runs directory")
    for name in ("engine", "native", "python", "terminal", "trunk", "ple", "tokenizer"):
        if not getattr(args, name).exists():
            parser.error(f"--{name} is missing")
    # Never inherit tuning overrides or credential-bearing API settings into either arm.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("WM_", "STRATA_", "CUDA_"))}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", WM_Q8_PLANES="1", WM_GRAPH="1",
               WM_SERVE_TRACE="ids", WM_SPEC="off")
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", args.port))
        with args.gpu_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return 0 if run(args, env) else 1
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"staging stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
