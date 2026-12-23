#!/usr/bin/env python3
"""Does the Rust server's memory grow without bound? CPU only, on upstream's mock engine (replies at once).

    /nvme/stratarustus-prod/venv/bin/python bench/serve/rust_rss.py --out bench/runs/rust-server/g6/rss-1 --work SCRATCH [--arena-max 2]

A conversation grows by about 5 KB (1.2K tokens) a turn up to --tokens, is then cut back (as a compaction does) and grows again, for --requests streaming
requests with `X-Strata-Seamless: 1`, and RSS is sampled every few requests. A server that holds memory for ever shows a rising line over the cycles;
one that only fragments levels off.
"""
import argparse, json, os, random, signal, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROD = Path(os.environ.get("STRATA_PROD", "/nvme/stratarustus-prod"))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--requests", type=int, default=600)
ap.add_argument("--tokens", type=int, default=100000)
ap.add_argument("--port", type=int, default=8196)
ap.add_argument("--arena-max", type=int, default=0, help="MALLOC_ARENA_MAX for the server (0: not set)")
ap.add_argument("--seamless", default="opt-in", help="STRATA_SEAMLESS for the server (opt-in or off)")
ap.add_argument("--jobs", action="store_true", help="the job-capable mock engine with a valid 12K-character memory: real compactions (server-side) run, and the client sends the whole history every turn, as chatus does")
ap.add_argument("--timing", action="store_true", help="STRATA_API_TIMING=1: per-stage lines in the server log")
ap.add_argument("--binary", default=str(HERE.parent.parent / "crates/strata-api/target/release/strata-api"))
a = ap.parse_args()
out, work = Path(a.out), Path(a.work)
out.mkdir(parents=True, exist_ok=True)
work.mkdir(parents=True, exist_ok=True)
(work / "seamless").mkdir(exist_ok=True)
script = work / "script.json"
script.write_text(json.dumps([[248046]]))
env = dict(os.environ, STRATA_API_TOKENIZER=str(PROD / "pack/tokenizer"), STRATA_SEAMLESS=a.seamless, STRATA_SEAMLESS_DIR=str(work / "seamless"),
           STRATA_SEAMLESS_START="65536", STRATA_SEAMLESS_RETAIN="12288",
           Q4S_MOCK_END_IDS="248046,248044", Q4S_MOCK_SCRIPT=str(script), Q4S_MOCK_RECORD=str(work / "gens.log"))
env.pop("STRATA_API_KEY", None)
if a.timing:
    env["STRATA_API_TIMING"] = "1"
if a.arena_max:
    env["MALLOC_ARENA_MAX"] = str(a.arena_max)
engine = [str(PROD / "terminal/tools/q4s_mock_engine.py")]
if a.jobs:
    sys.path.insert(0, str(PROD / "terminal")); sys.path.insert(0, str(PROD / "terminal/tools"))
    from strata_tokenizer import Tokenizer  # noqa: E402
    tdir = PROD / "pack/tokenizer"
    vocab = json.load(open(tdir / "vocab.json"))
    tok = Tokenizer(sorted(vocab, key=vocab.get), open(tdir / "merges.txt").read().splitlines(), json.load(open(tdir / "token_type.json")), pre="qwen4")
    corpus = [w for w in (HERE.parent.parent / "ARCHITECTURE.md").read_text().split() if w.isalpha()] or ["alpha"]
    memory = "".join(f"## {h}\n" + " ".join(corpus[(i * 977 + j) % len(corpus)] for j in range(380)) + "\n" for i, h in enumerate(("Objectives", "Facts", "Identifiers", "Decisions", "Pending")))
    env["MOCK_MEMORIES"] = json.dumps([tok.encode(memory, parse_special=False)])
    env["STRATA_SEAMLESS_MIN_GAP_S"] = "0"
    engine = [str(HERE / "mock_jobs_engine.py")]
proc = subprocess.Popen([a.binary, f"127.0.0.1:{a.port}", "qwen4-35b-a3b-mock", "--", "python3", *engine, "--serve", "--max-ctx", "147456"],
                        env=env, stdout=open(work / "server.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
url = f"http://127.0.0.1:{a.port}"


def rss_mb(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024, 1)


def post(messages):
    body = {"model": "qwen4-35b-a3b-mock", "messages": messages, "max_tokens": 8, "stream": True, "temperature": 0}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "X-Strata-Seamless": "1"})
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()


try:
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit("server did not come up")
    rng = random.Random(5)
    words = [w for w in (HERE.parent.parent / "ARCHITECTURE.md").read_text().split() if w.isalpha()] or ["alpha", "beta", "gamma"]
    per_turn = 5000
    messages = [{"role": "system", "content": "You are an assistant."}]
    chars = 0
    samples = []
    t0 = time.time()
    for i in range(a.requests):
        text = " ".join(rng.choice(words) for _ in range(per_turn // 6))
        messages.append({"role": "user", "content": f"Note {i}: {text}"})
        post(messages)
        messages.append({"role": "assistant", "content": "ok"})
        chars += per_turn
        if chars / 4.2 > a.tokens and not a.jobs:        # a client-side cut (what a compaction does to the prompt); with --jobs the server compacts and the client keeps sending everything
            keep = 10
            messages = messages[:1] + messages[-keep * 2:]
            chars = per_turn * keep
        if i % 5 == 0:
            samples.append({"request": i, "seconds": round(time.time() - t0, 1), "rss_mb": rss_mb(proc.pid), "messages": len(messages)})
            print(samples[-1], flush=True)
    (out / "samples.json").write_text(json.dumps({"args": vars(a), "samples": samples}, indent=1))
finally:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
