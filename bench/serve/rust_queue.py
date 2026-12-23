#!/usr/bin/env python3
"""G5b: what the Rust server does with several clients at once, on the real engine (the Python server alongside for what it should do).

    /nvme/stratarustus-prod/venv/bin/python bench/serve/rust_queue.py --out bench/runs/rust-server/g5/queue-1 --work SCRATCH

The engine serves one reply at a time, so the others wait in line. Three tests, per arm:
  Q1 a long reply is running; a second request and a third arrive behind it; the third hangs up while waiting.
     The second must still be answered (right content), the hang-up must leave nothing behind (the next request is quick, /metrics idle).
  Q2 six short requests at once (staggered by 40 ms): all answered 200, each with its own answer, in order of arrival.
  Q3 a hang-up while a request WAITS must not stop the reply that is running (it finishes with finish=length).
Production is stopped for the run and restored at the end.
"""
import argparse
import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rust_real_gate as g  # noqa: E402


def post(base, text, max_tokens=24, stream=False, timeout=300):
    body = g.chat([{"role": "user", "content": text}], max_tokens=max_tokens, stream=stream, **g.NO_THINK)
    return g.http("POST", base + "/v1/chat/completions", body, timeout=timeout)


def content(raw):
    try:
        return json.loads(raw)["choices"][0]["message"]["content"]
    except Exception:
        return raw[:100].decode("utf-8", "replace")


def metrics_state(base):
    try:
        status, _, raw = g.http("GET", base + "/metrics", headers={"Authorization": "Bearer " + g.KEY}, timeout=5)
        d = json.loads(raw)
        return {"state": d["live"].get("state"), "queued": d["live"].get("queued", d.get("engine", {}).get("queued"))}
    except Exception as error:
        return {"error": repr(error)}


def hang_up_while_waiting(base, text, after_s):
    """send a request and close the socket after `after_s` without reading"""
    host, port = base.replace("http://", "").split(":")
    body = json.dumps(g.chat([{"role": "user", "content": text}], max_tokens=24, **g.NO_THINK)).encode()
    s = socket.create_connection((host, int(port)), timeout=10)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + g.KEY.encode() + b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    time.sleep(after_s)
    s.close()


def run_arm(arm):
    base = arm.base
    out = {}
    post(base, "Hi", 4)   # warm
    # Q1
    results = {}

    def long_one():
        t = time.time()
        status, _, raw = post(base, "Write a long story about a lighthouse keeper.", 300)
        results["long"] = {"status": status, "seconds": round(time.time() - t, 2), "finish": (json.loads(raw)["choices"][0]["finish_reason"] if status == 200 else None)}

    def second():
        t = time.time()
        status, _, raw = post(base, "Name the capital of France in one word.")
        results["second"] = {"status": status, "seconds": round(time.time() - t, 2), "answer": content(raw)}

    t_long = threading.Thread(target=long_one)
    t_second = threading.Thread(target=second)
    t_long.start()
    time.sleep(0.6)
    t_second.start()
    time.sleep(0.3)
    results["metrics_waiting"] = metrics_state(base)
    hang_up_while_waiting(base, "This request is abandoned.", 0.4)
    t_long.join()
    t_second.join()
    t = time.time()
    status, _, raw = post(base, "Name the capital of Italy in one word.")
    results["after"] = {"status": status, "seconds": round(time.time() - t, 2), "answer": content(raw)}
    time.sleep(0.5)
    results["metrics_after"] = metrics_state(base)
    out["Q1"] = results
    # Q2
    answers = {}
    order = []
    lock = threading.Lock()
    questions = [("a", "Name one colour."), ("b", "Name one animal."), ("c", "Name one fruit."), ("d", "Name one country."), ("e", "Name one river."), ("f", "Name one planet.")]

    def one(tag, text):
        status, _, raw = post(base, text, 12)
        with lock:
            order.append(tag)
            answers[tag] = {"status": status, "answer": content(raw)}

    threads = []
    began = time.time()
    for tag, text in questions:
        th = threading.Thread(target=one, args=(tag, text))
        th.start()
        threads.append(th)
        time.sleep(0.04)
    for th in threads:
        th.join()
    out["Q2"] = {"seconds": round(time.time() - began, 2), "order": "".join(order), "answers": answers}
    # Q3: a hang-up of a waiting request must not stop the running reply
    res = {}

    def long_again():
        status, _, raw = post(base, "Write a long story about a dragon.", 200)
        body = json.loads(raw)
        res["long"] = {"status": status, "finish": body["choices"][0]["finish_reason"], "tokens": body["usage"]["completion_tokens"]}

    th = threading.Thread(target=long_again)
    th.start()
    time.sleep(0.5)
    hang_up_while_waiting(base, "Abandoned too.", 0.2)
    th.join()
    out["Q3"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", default="rust,python")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    was_up = g.http("GET", "http://127.0.0.1:8080/health", timeout=5)[0] == 200
    try:
        if was_up:
            g.log("stopping production")
            g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
        if not g.wait_gpus_free(180):
            raise SystemExit("GPUs not free")
        for name in args.arms.split(","):
            arm = g.Arm(name, Path(args.work) / name)
            try:
                g.log(f"{name}: started in {arm.start()} s")
                results[name] = run_arm(arm)
            except Exception as error:
                results[name] = {"exception": repr(error)}
            finally:
                arm.stop()
            g.log(f"{name}: {json.dumps(results[name])[:300]}")
    finally:
        (out / "results.json").write_text(json.dumps(results, indent=1))
        if was_up:
            g.log("restoring production")
            g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"])
            print("production health:", g.wait_health("http://127.0.0.1:8080", 300))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
