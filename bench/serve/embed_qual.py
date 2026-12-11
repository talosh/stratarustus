#!/usr/bin/env python3
"""Q6F-E: qualification of the in-process embedding service (EM6) of `strata-wm --serve`.

usage: embed_qual.py <doc .tokens> <big .tokens> <out json> [--exe target/q6f/release/strata-wm]
       [--embed-exe target/q6f/release/strata-embed] [--ref-port 8196] [--port 8197]

Reference: `strata-embed serve --backend cpu` (the CPU path, CORRECTNESS.md "Embeddings"), no GPU.
  E1 idle: every corpus input, 1 - cos <= 1e-4 against the CPU reference.
  E2 concurrent: embedding requests in a loop while the engine prefills <doc>; every vector within tolerance, the
     engine's ids equal those of the same prompt without concurrent requests, latencies recorded.
  E3 pressure: a prompt of <big> tokens (capacity just above it) makes the engine take the service's memory
     (C8 promotion calls guest_release); afterwards the service answers again within tolerance.
The corpus texts are written for this test.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proto  # noqa: E402

CORPUS = [
    "hello",
    "How do I reset a forgotten router password?",
    "The quarterly report shows revenue grew while costs stayed flat.",
    "def add(a, b):\n    return a + b\n",
    "fn main() { let v: Vec<u32> = (0..10).collect(); println!(\"{:?}\", v); }",
    "SELECT name, count(*) FROM orders GROUP BY name HAVING count(*) > 3;",
    "Café, naïve, Zürich, Ελληνικά, 日本語のテキスト, emoji 🚀✨",
    "A cat sat quietly on the warm windowsill, watching the rain.",
    "Rain fell on the window while a cat rested on the sill.",
    "Interest rates and inflation expectations moved in opposite directions.",
    "   leading and trailing spaces   ",
    "x" * 300,
    " ".join(f"Sentence {i} describes a step in assembling a wooden bookshelf with screws, panels and a small hex key."
             for i in range(40)),
]
TOL = 1e-4


def post(port, inputs, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=json.dumps({"input": inputs}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])], time.time() - t0


def wait_health(port, proc, secs=120):
    t0 = time.time()
    while time.time() - t0 < secs:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("process exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"no health on {port}")


def health(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
        return json.load(r)


def one_minus_cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 1 - dot / (na * nb)


def check(vecs, ref):
    d = [one_minus_cos(a, b) for a, b in zip(vecs, ref)]
    return max(d), all(x <= TOL for x in d) and len(vecs) == len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("big")
    ap.add_argument("out")
    ap.add_argument("--exe", default="target/q6f/release/strata-wm")
    ap.add_argument("--embed-exe", default="target/q6f/release/strata-embed")
    ap.add_argument("--ref-port", type=int, default=8196)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--log", default="/dev/null")
    a = ap.parse_args()
    doc = [int(x) for x in open(a.doc).read().split(",")]
    big = [int(x) for x in open(a.big).read().split(",")]
    res = {"tol": TOL, "doc_tokens": len(doc), "big_tokens": len(big)}

    ref_p = subprocess.Popen([a.embed_exe, "serve", "--backend", "cpu", "--listen", f"127.0.0.1:{a.ref_port}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_health(a.ref_port, ref_p)
        ref = [post(a.ref_port, [t])[0][0] for t in CORPUS]
    finally:
        ref_p.terminate()
        ref_p.wait()

    cap = len(big) + 512
    with proto.Engine(exe=a.exe, max_context=cap, extra_args=["--embed-port", str(a.port)], log=a.log) as en:
        wait_health(a.port, None)
        # E1: idle, one request per input and one batched request
        single = [post(a.port, [t])[0][0] for t in CORPUS]
        batch, bt = post(a.port, CORPUS)
        m1, ok1 = check(single, ref)
        m1b, ok1b = check(batch, ref)
        res["E1"] = {"pass": ok1 and ok1b, "max_1mcos_single": m1, "max_1mcos_batch": m1b, "batch_s": bt}
        print("E1", res["E1"], flush=True)

        # E2: concurrent with a long prefill; reference ids without concurrency first (fresh state each time)
        en.gen([2, 9707], 1)
        quiet = en.gen(doc, 64)
        en.gen([2, 9707], 1)
        stop = threading.Event()
        lat, worst, fails = [], 0.0, 0

        def loop():
            nonlocal worst, fails
            i = 0
            while not stop.is_set():
                try:
                    v, dt = post(a.port, [CORPUS[i % len(CORPUS)]])
                    lat.append(dt)
                    worst = max(worst, one_minus_cos(v[0], ref[i % len(CORPUS)]))
                except Exception:
                    fails += 1
                i += 1

        th = threading.Thread(target=loop)
        th.start()
        busy = en.gen(doc, 64)
        stop.set()
        th.join()
        lat.sort()
        res["E2"] = {
            "pass": busy["tokens"] == quiet["tokens"] and fails == 0 and worst <= TOL and len(lat) > 0,
            "ids_same": busy["tokens"] == quiet["tokens"],
            "requests": len(lat), "failures": fails, "max_1mcos": worst,
            "lat_p50_ms": 1e3 * lat[len(lat) // 2] if lat else None, "lat_max_ms": 1e3 * lat[-1] if lat else None,
            "prefill_s_quiet": float(quiet["done"][2]) / 1e3 if quiet["done"] else None,
            "prefill_s_busy": float(busy["done"][2]) / 1e3 if busy["done"] else None,
        }
        print("E2", res["E2"], flush=True)

        # E3: the big prompt takes the service's memory; then the service must answer again
        en.gen([2, 9707], 1)
        h0 = health(a.port)
        r = en.gen(big, 16)
        h1 = health(a.port)
        after, at = post(a.port, CORPUS)
        h2 = health(a.port)
        m3, ok3 = check(after, ref)
        res["E3"] = {"pass": r["done"] is not None and ok3, "llm_ok": r["done"] is not None, "max_1mcos": m3,
                     "first_request_s": at, "released_by_engine": h1["releases"] > h0["releases"],
                     "health_before": h0, "health_after_big": h1, "health_after_request": h2,
                     "big_prefill_s": float(r["done"][2]) / 1e3 if r["done"] else None}
        print("E3", res["E3"], flush=True)
    res["all_pass"] = all(res[k]["pass"] for k in ("E1", "E2", "E3"))
    json.dump(res, open(a.out, "w"), indent=1)
    print("all_pass", res["all_pass"])


if __name__ == "__main__":
    main()
