#!/usr/bin/env python3
"""G6b: the server's own cost per turn on a 28,000-message / 66 MB chat with a compaction record, Python (production's code as deployed) against Rust,
interleaved (python, rust, rust, python), on upstream's mock engine (replies at once), so the wall time is the server: parse, normalise, hash, view,
render, encode. Rust is also timed on the same next turn sent as a tail with `strata_base`. CPU only.

    /nvme/stratarustus-prod/venv/bin/python bench/serve/rust_scale.py --out bench/runs/rust-server/g6/scale-1 --work SCRATCH
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PROD = Path(os.environ.get("STRATA_PROD", "/nvme/stratarustus-prod"))
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--order", default="python,rust,rust,python")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--messages", type=int, default=28000)
ap.add_argument("--module", default=str(REPO / "tools/seamless/server"))
ap.add_argument("--binary", default=str(REPO / "crates/strata-api/target/release/strata-api"))
a = ap.parse_args()
out, work = Path(a.out), Path(a.work)
out.mkdir(parents=True, exist_ok=True)
PORT = 8099


def up(url, seconds=120):
    t = time.time()
    while time.time() - t < seconds:
        try:
            urllib.request.urlopen(url + "/health", timeout=3).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def run_arm(name, n):
    d = work / f"{name}-{n}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "seamless").mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{PORT}"
    if name == "python":
        subprocess.run([str(HERE / "mock_server.sh"), "start", str(d), str(PORT), "STRATA_SEAMLESS=opt-in"], check=True, capture_output=True)
        stop = lambda: subprocess.run([str(HERE / "mock_server.sh"), "stop", str(d)], capture_output=True)  # noqa: E731
    else:
        # the Rust server reads records.json when it starts (the Python one at its first seamless request): write the record first
        subprocess.run([sys.executable, str(HERE / "server_scale.py"), "--url", url, "--seamless-dir", str(d / "seamless"), "--module", a.module, "--messages", str(a.messages),
                        "--records-only", "--out", str(d / "records-only.json")], check=True, capture_output=True)
        script = d / "script.json"
        script.write_text(json.dumps([[248046]]))
        env = dict(os.environ, STRATA_API_TOKENIZER=str(PROD / "pack/tokenizer"), STRATA_SEAMLESS="opt-in", STRATA_SEAMLESS_DIR=str(d / "seamless"),
                   Q4S_MOCK_END_IDS="248046,248044", Q4S_MOCK_SCRIPT=str(script), Q4S_MOCK_RECORD=str(d / "gens.log"))
        env.pop("STRATA_API_KEY", None)
        proc = subprocess.Popen([a.binary, f"127.0.0.1:{PORT}", "qwen4-35b-a3b-mock", "--", "python3", str(PROD / "terminal/tools/q4s_mock_engine.py"), "--serve", "--max-ctx", "147456"],
                                env=env, stdout=open(d / "server.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
        stop = lambda: os.killpg(proc.pid, signal.SIGTERM)  # noqa: E731
    try:
        if not up(url):
            raise SystemExit(f"{name} did not come up")
        cmd = [sys.executable, str(HERE / "server_scale.py"), "--url", url, "--seamless-dir", str(d / "seamless"), "--module", a.module,
               "--messages", str(a.messages), "--reps", str(a.reps), "--out", str(out / f"{name}-{n}.json")] + (["--base"] if name == "rust" else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"{name}-{n}.out").write_text(r.stdout + r.stderr)
        print(f"== {name} {n}\n{r.stdout}{r.stderr[-400:]}", flush=True)
        if name == "python":
            pids = [(d / "server.pid").read_text().strip()] if (d / "server.pid").exists() else []
            if pids:
                rss = next((int(l.split()[1]) // 1024 for l in open(f"/proc/{pids[0]}/status") if l.startswith("VmRSS:")), None)
                peak = next((int(l.split()[1]) // 1024 for l in open(f"/proc/{pids[0]}/status") if l.startswith("VmHWM:")), None)
                print(f"   Python server memory after the run: RSS {rss} MB, peak {peak} MB", flush=True)
        if name == "rust":
            rss = next((int(l.split()[1]) // 1024 for l in open(f"/proc/{proc.pid}/status") if l.startswith("VmRSS:")), None)
            peak = next((int(l.split()[1]) // 1024 for l in open(f"/proc/{proc.pid}/status") if l.startswith("VmHWM:")), None)
            print(f"   Rust server memory after the run: RSS {rss} MB, peak {peak} MB", flush=True)
    finally:
        stop()
        time.sleep(3)


counts = {}
for name in a.order.split(","):
    counts[name] = counts.get(name, 0) + 1
    run_arm(name, counts[name])
