#!/usr/bin/env python3
"""G5: what the Rust server does when things under it die, on the real engine.

    python3 bench/serve/rust_resilience.py --out bench/runs/rust-server/g5/res-1 --work SCRATCH

Stops production (`llama-ctl use off`), starts the Rust server like production does (vision on), and then:
  1. the engine is killed (SIGKILL) in the middle of a stream: the client gets an end or an error and is not left hanging;
     /health says 503 while the engine restarts and 200 again after; the next request answers, and equals the one before the kill (greedy)
  2. the engine is killed while idle: the same recovery
  3. the picture reader is killed: the next picture request starts it again and is answered like the one before
  4. a client leaves a stream: the engine is stopped, the next request is answered at once
  5. SIGTERM to the server: it ends, and the engine, the picture reader and the GPU memory go with it
Production is restored at the end, whatever happened.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rust_real_gate as g  # noqa: E402


def pids(pattern, parent=None):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    found = [int(p) for p in out]
    if parent is not None:
        found = [p for p in found if ppid(p) == parent]
    return found


def ppid(pid):
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
    except OSError:
        return -1


def health(base):
    try:
        status, _, body = g.http("GET", base + "/health", timeout=3)
        return status
    except Exception:
        return 0


def wait_status(base, want, seconds):
    began = time.time()
    while time.time() - began < seconds:
        if health(base) == want:
            return round(time.time() - began, 1)
        time.sleep(0.25)
    return None


def ask(base, text, max_tokens=24, **kw):
    status, _, raw = g.http("POST", base + "/v1/chat/completions", g.chat([{"role": "user", "content": text}], max_tokens=max_tokens, **g.NO_THINK, **kw), timeout=300)
    try:
        body = json.loads(raw)
        return status, (body["choices"][0]["message"]["content"] if status == 200 else body.get("error", {}).get("message"))
    except Exception:
        return status, raw[:200].decode("utf-8", "replace")


def open_stream(base, text, max_tokens=1500):
    body = g.chat([{"role": "user", "content": text}], max_tokens=max_tokens, stream=True, **g.NO_THINK)
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    request.add_header("Authorization", "Bearer " + g.KEY)
    request.add_header("Content-Type", "application/json")
    return g.OPENER.open(request, timeout=120)


def fresh_picture(text):
    import base64
    import io
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (640, 240), "white")
    ImageDraw.Draw(image).text((30, 70), text, fill="black", font=ImageFont.load_default(size=88))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--arm", default="rust", choices=("rust", "python"), help="python: the same checks on the Python server, for what the Rust one should do")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g.PICTURES = True
    results = {}
    was_up = g.http("GET", "http://127.0.0.1:8080/health", timeout=5)[0] == 200
    arm = None
    try:
        if was_up:
            g.log("stopping production")
            g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
        if not g.wait_gpus_free(180):
            raise SystemExit("GPUs not free")
        arm = g.Arm(args.arm, Path(args.work) / args.arm)
        g.log(f"started in {arm.start()} s")
        base, server = arm.base, arm.proc.pid
        pic = g.pictures_for_cases()["png"]
        picture_body = lambda url=None: g.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url or pic}}, {"type": "text", "text": "What is written in the image? Answer with the text only."}]}], max_tokens=16, **g.NO_THINK)  # noqa: E731
        def picture(url=None):
            status, _, raw = g.http("POST", base + "/v1/chat/completions", picture_body(url), timeout=300)
            try:
                return status, json.loads(raw)["choices"][0]["message"]["content"] if status == 200 else json.loads(raw)["error"]["message"]
            except Exception:
                return status, raw[:120].decode("utf-8", "replace")

        ref_text = ask(base, "Name the capital of France in one word.")
        ref_picture = picture()
        results["reference"] = {"text": ref_text, "picture": ref_picture}
        g.log(f"reference: {ref_text} / {ref_picture}")
        engine = lambda: next(iter(pids("^/nvme/stratarustus-prod/bin/strata-wm --serve", None)), None)  # noqa: E731

        # 1. the engine dies in the middle of a stream
        victim = engine()
        stream = open_stream(base, "Write a long story about a lighthouse keeper.")
        seen = 0
        while seen < 6:
            if stream.readline().startswith(b"data:"):
                seen += 1
        os.kill(victim, signal.SIGKILL)
        killed = time.time()
        events, error_text, done, closed = 0, None, False, False
        try:
            while True:
                line = stream.readline()
                if not line:
                    closed = True
                    break
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                    else:
                        events += 1
                        try:
                            body = json.loads(payload)
                            if isinstance(body, dict) and body.get("error"):
                                error_text = body["error"].get("message") if isinstance(body["error"], dict) else str(body["error"])
                        except ValueError:
                            pass
        except Exception as error:
            error_text = f"client exception {error!r}"
        results["kill_mid_stream"] = {"events_after_kill": events, "error_event": error_text, "done_marker": done, "stream_closed": closed,
                                      "seconds_to_end": round(time.time() - killed, 2)}
        down = wait_status(base, 503, 10)
        up = wait_status(base, 200, 180)
        results["kill_mid_stream"].update({"health_503_after_s": down, "health_200_again_after_s": up, "new_engine": engine() not in (None, victim)})
        after = ask(base, "Name the capital of France in one word.")
        results["kill_mid_stream"]["same_answer_after"] = after == ref_text
        g.log(f"1. {results['kill_mid_stream']}")

        # 2. the engine dies idle
        victim = engine()
        os.kill(victim, signal.SIGKILL)
        killed = time.time()
        down = wait_status(base, 503, 10)
        up = wait_status(base, 200, 180)
        after = ask(base, "Name the capital of France in one word.")
        results["kill_idle"] = {"health_503_after_s": down, "health_200_again_after_s": up, "request_status": after[0], "same_answer_after": after == ref_text,
                                "seconds_to_answer": round(time.time() - killed, 1)}
        g.log(f"2. {results['kill_idle']}")

        # 3. the picture reader dies
        readers = pids("^/nvme/strata-vision/build/bin/strata-vision --mmproj")
        for p in readers:
            os.kill(p, signal.SIGKILL)
        time.sleep(1)
        began = time.time()
        again = picture(fresh_picture("QUARTZ 5208"))        # not in the reader's cache: it has to be encoded, so the reader has to be started again
        results["kill_reader"] = {"killed": readers, "fresh_picture_after": again, "answered": again[0] == 200 and bool(str(again[1]).strip()), "seconds": round(time.time() - began, 1),
                                  "reader_running_again": bool(pids("^/nvme/strata-vision/build/bin/strata-vision --mmproj"))}
        results["kill_reader"]["cached_picture_still_answers"] = picture() == ref_picture
        g.log(f"3. {results['kill_reader']}")

        # 4. a client leaves a stream
        stream = open_stream(base, "Write a very long story about a harbour.")
        seen = 0
        while seen < 8:
            if stream.readline().startswith(b"data:"):
                seen += 1
        stream.close()
        time.sleep(0.5)
        began = time.time()
        after = ask(base, "Name the capital of France in one word.")
        results["client_leaves"] = {"seconds_to_next_answer": round(time.time() - began, 2), "same_answer_after": after == ref_text}
        g.log(f"4. {results['client_leaves']}")

        # 5. SIGTERM
        before_pids = {"server": server, "engine": engine(), "readers": pids("^/nvme/strata-vision/build/bin/strata-vision --mmproj")}
        os.kill(server, signal.SIGTERM)          # the server only: it has to take its children down itself
        began = time.time()
        server_gone = engine_gone = readers_gone = None
        while time.time() - began < 90 and None in (server_gone, engine_gone, readers_gone):
            now = round(time.time() - began, 1)
            if server_gone is None and arm.proc.poll() is not None:
                server_gone = now
            if engine_gone is None and not engine():
                engine_gone = now
            if readers_gone is None and not pids("^/nvme/strata-vision/build/bin/strata-vision --mmproj"):
                readers_gone = now
            time.sleep(0.25)
        freed = g.wait_gpus_free(60)
        results["sigterm"] = {"before": before_pids, "server_exit_s": server_gone, "engine_gone_s": engine_gone, "reader_gone_s": readers_gone,
                              "exit_code": arm.proc.returncode, "gpus_free": freed}
        g.log(f"5. {results['sigterm']}")
        arm.proc = None
    finally:
        if arm is not None and arm.proc is not None:
            arm.stop()
        (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
        if was_up:
            g.log("restoring production")
            g.log(g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"]).stdout[-200:])
            g.log(f"production health: {g.wait_health('http://127.0.0.1:8080', 600)}")
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
