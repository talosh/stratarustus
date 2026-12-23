#!/usr/bin/env python3
"""G7: the cutover rehearsal, with the real client. Production's own launch script with the switch of `tools/serve/cutover.sh` (a copy), on port 8080 with the real
engine, vision and seamless, then chatus's own live tests against it, interleaved with the same tests on the Python server production runs now.

    /nvme/stratarustus-prod/venv/bin/python bench/serve/rust_rehearsal.py --out bench/runs/rust-server/g7/rehearsal-1 --work SCRATCH \
        --chatus /nvme/stratachatus --order rust,python,python,rust

For a rust round: production is stopped (`llama-ctl use off`), the switched `run.sh 144k` is started the way the service would start it (a copy of production's
seamless directory, so production's own records are not touched), the smoke checks and the chatus tests run, the server is stopped with SIGTERM, and
production is restored. A python round tests the production server as it is (nothing is stopped). Production is restored at the end whatever happened.
chatus runs with its own config copied without the keys, and its state directories in the scratch tree.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rust_real_gate as g  # noqa: E402

REPO = HERE.parent.parent
PROD = Path("/nvme/stratarustus-prod")
URL = "http://127.0.0.1:8080"


def get(path, headers=None, timeout=20):
    request = urllib.request.Request(URL + path, headers=headers or {})
    with g.OPENER.open(request, timeout=timeout) as r:
        return r.status, r.read()


def post(path, body, timeout=600):
    request = urllib.request.Request(URL + path, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    try:
        with g.OPENER.open(request, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def smoke(out):
    """what a client and the host's scripts touch: health, models, props, metrics, a reply, a picture, the embeddings listener"""
    res = {}
    res["health"] = json.loads(get("/health")[1])
    res["models"] = [m["id"] for m in json.loads(get("/v1/models")[1])["data"]]
    props = json.loads(get("/props")[1])
    res["props"] = {"n_ctx": props["default_generation_settings"]["n_ctx"], "vision": props.get("modalities", {}).get("vision")}
    code, reply = post("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "Name the capital of France in one word."}], "max_tokens": 16,
                                                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    res["text"] = (code, reply["choices"][0]["message"]["content"] if code == 200 else reply)
    pic = g.pictures_for_cases()["png"]
    code, reply = post("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": pic}}, {"type": "text", "text": "What is written in the image? Answer with the text only."}]}],
        "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    res["picture"] = (code, reply["choices"][0]["message"]["content"] if code == 200 else reply)
    metrics = json.loads(get("/metrics")[1])
    res["metrics"] = {"state": metrics["live"]["state"], "requests": metrics["totals"]["requests"], "last": {k: metrics["requests"][0].get(k) for k in ("finish", "prompt_tokens", "output_tokens")}}
    prom = get("/metrics", {"Accept": "text/plain"})[1].decode()
    res["prometheus_lines"] = len([l for l in prom.splitlines() if l and not l.startswith("#")])
    request = urllib.request.Request("http://127.0.0.1:8095/v1/embeddings", data=json.dumps({"model": "bge-small-en-v1.5", "input": "hello"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
    with g.OPENER.open(request, timeout=30) as r:
        res["embedding_dims"] = len(json.loads(r.read())["data"][0]["embedding"])
    (out / "smoke.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def chatus(args, out, name):
    xdg = args.work / "xdg"
    (xdg / "config/chatus").mkdir(parents=True, exist_ok=True)
    lines = [l for l in (Path.home() / ".config/chatus/config.toml").read_text().splitlines() if not l.startswith("api_key")]
    (xdg / "config/chatus/config.toml").write_text("\n".join(lines) + "\n")
    env = dict(os.environ, XDG_CONFIG_HOME=str(xdg / "config"), XDG_DATA_HOME=str(xdg / "data"), XDG_STATE_HOME=str(xdg / "state"), XDG_CACHE_HOME=str(xdg / "cache"),
               CARGO_TARGET_DIR=str(args.work / "chatus-target"), CHATUS_BENCH_OUT=str(out.resolve() / f"{name}-bench.json"), CHATUS_BENCH_GAP="8", CHATUS_BENCH_TURNS="4")
    results = {}
    for test in args.tests.split(","):
        began = time.time()
        r = subprocess.run(["cargo", "test", "--offline", "--bin", "chatus", test, "--", "--ignored", "--nocapture"], cwd=args.chatus, env=env, capture_output=True, text=True, timeout=1800)
        (out / f"{name}-{test}.out").write_text(r.stdout + r.stderr)
        results[test] = {"ok": r.returncode == 0, "seconds": round(time.time() - began, 1)}
        g.log(f"{name}: {test}: {'ok' if r.returncode == 0 else 'FAILED'} in {results[test]['seconds']} s")
    try:
        bench = json.loads((out / f"{name}-bench.json").read_text())
        # chatus 0.5.64 writes the per-turn figures under "rows" ("turns" is their count); older versions wrote the list under "turns"
        rows = bench.get("rows") if isinstance(bench.get("rows"), list) else bench.get("turns", [])
        results["bench"] = {"facts": bench.get("facts_recalled"), "turns": [{k: t.get(k) for k in ("prompt_tokens", "ttft_s", "reply_done_s", "server_reused", "server_prompt_ms", "error")} for t in rows]}
    except Exception as error:  # noqa: BLE001
        results["bench"] = {"error": repr(error)}
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--chatus", default="/nvme/stratachatus")
    ap.add_argument("--order", default="rust,python,python,rust")
    ap.add_argument("--tests", default="live_strata_stage_preempt_and_activate,bench_context")
    args = ap.parse_args()
    out, args.work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    args.chatus = Path(args.chatus)
    summary = {}
    counts = {}
    was_up = g.is_up(URL + "/health")
    server = None
    try:
        for name in args.order.split(","):
            counts[name] = counts.get(name, 0) + 1
            label = f"{name}-{counts[name]}"
            g.log(f"== {label}")
            if name == "rust":
                if was_up:
                    g.log("stopping production")
                    g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
                if not g.wait_gpus_free(180):
                    raise SystemExit("GPUs not free")
                seam = args.work / f"seam-{label}"
                if seam.exists():
                    shutil.rmtree(seam)
                shutil.copytree(PROD / "home/seamless", seam)
                launch = args.work / "launch"          # production's launcher with the switch on, exactly as the cutover makes it
                shutil.rmtree(launch, ignore_errors=True)
                (launch / "bin").mkdir(parents=True)
                shutil.copy(PROD / "bin/run.sh", launch / "bin/run.sh")
                cut = dict(os.environ, STRATA_PROD=str(launch), STRATA_API_BUILD=os.environ.get("STRATA_API_BIN", str(REPO / "crates/strata-api/target/release/strata-api")))
                for step in ("install", "enable"):
                    subprocess.run(["bash", str(REPO / "tools/serve/cutover.sh"), step], env=cut, check=True)
                env = dict(os.environ, STRATA_SEAMLESS_DIR=str(seam), STRATA_PROD=str(PROD))
                env.pop("STRATA_API_KEY", None)
                log = open(args.work / f"server-{label}.log", "wb")
                server = subprocess.Popen(["bash", str(launch / "bin/run.sh"), "144k"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                began = time.time()
                if not g.wait_health(URL, 600):
                    raise SystemExit("the Rust server did not come up")
                g.log(f"up after {round(time.time() - began)} s")
                summary[label] = {"smoke": smoke(out)}
                subprocess.run([sys.executable, str(HERE / "rust_routes_live.py"), "--url", URL, "--out", str(out / f"routes-{label}.json"), *(["--against", str(out.parent / "routes-python.json")] if (out.parent / "routes-python.json").exists() else [])])
                g.log(f"smoke: {summary[label]['smoke']}")
            else:
                summary[label] = {}
                if not g.is_up(URL + "/health"):
                    g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"])
                    g.wait_health(URL, 600)
            summary[label]["chatus"] = chatus(args, out, label)
            if name == "rust":
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=90)
                    summary[label]["exit_code"] = server.returncode
                except subprocess.TimeoutExpired:
                    summary[label]["exit_code"] = "did not exit in 90 s"
                    os.killpg(server.pid, signal.SIGKILL)
                server = None
                summary[label]["gpus_free_after"] = g.wait_gpus_free(90)
                if was_up:
                    g.log("restoring production")
                    g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"])
                    g.log(f"production health: {g.wait_health(URL, 600)}")
            (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    finally:
        if server is not None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=60)
            except Exception:  # noqa: BLE001
                pass
        if was_up and g.http("GET", URL + "/health", timeout=5)[0] != 200:
            g.log("restoring production")
            g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"])
            g.log(f"production health: {g.wait_health(URL, 600)}")
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
