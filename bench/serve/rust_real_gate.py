#!/usr/bin/env python3
"""G3: the Python server and the Rust server on the REAL engine, same cases, greedy sampling.

    python3 bench/serve/rust_real_gate.py --out bench/runs/rust-server/g3/gate-1 [--arms python,rust] [--keep-production-down]

What it does (the owner allowed the GPUs for tests, 2026-12-22):
  1. checks nobody is using production, stops it (`llama-ctl use off`), waits for free cards
  2. per arm: starts the server (python: the staging install, serve/server.py; rust: strata-api) on the same engine binary
     with the same engine arguments (no pictures: the Rust server has none yet), runs the cases, stops it
  3. restores production (`llama-ctl use 144k q6`) in a finally block and checks it answers
  4. compares the arms case by case and writes <out>/results.json and <out>/summary.txt

The cases are greedy (temperature 0) so the two arms must give the same text; they cover thinking, tool calls and a tool
loop, streaming, Unicode, stop strings, logprobs, a long prompt and its prefix reuse, a cancelled stream followed by a
normal request, two requests at once, a prompt over the context, and the small routes.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PROD = Path(os.environ.get("STRATA_PROD", "/nvme/stratarustus-prod"))
STAGE = Path(os.environ.get("STRATA_STAGE", "/nvme/stratarustus-stage-rtx"))
DATA = Path(os.environ.get("STRATA_DATA", "/nvme/stratarustus-data"))
MODEL_DIR = DATA / "models/qwen4-35b-a3b"
TRUNK = MODEL_DIR / "trunk40-UD-Q6_K_XL.gguf"
SHARD2 = MODEL_DIR / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
EMBED = "/home/agent/ext/embed-models/bge-small-en-v1.5-q8_0.gguf"
MODEL = "qwen4-35b-a3b-ud-q6_k_xl"
CTX = 147456
KEY = "gate-test-key"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ENGINE_ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", "WM_SPEC_LENIENT": "0",
              "LD_LIBRARY_PATH": "/usr/local/cuda-12.9/lib64"}
PICTURES = False
ENGINE_ARGS = ["--serve", "--max-context", str(CTX), "--embed-model", EMBED, str(TRUNK), str(SHARD2),
               "--vram-reserve-mib", "700", "--layer-split", "auto"]


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def http(method, url, body=None, headers=None, timeout=900):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", "Bearer " + KEY)
    request.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        request.add_header(k, v)
    try:
        with OPENER.open(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def is_up(url):
    """Does `url` answer 200? A refused connection is "no" (production is down already, when a harness ran before this one with --keep-production-down)."""
    try:
        return http("GET", url, timeout=5)[0] == 200
    except OSError:
        return False


def wait_health(base, seconds):
    end = time.time() + seconds
    while time.time() < end:
        try:
            status, _, body = http("GET", base + "/health", timeout=5)
            if status == 200 and json.loads(body).get("loaded", True):
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def gpus_free(limit_mib=1500):
    out = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").stdout.split()
    return all(int(v) < limit_mib for v in out)


def wait_gpus_free(seconds=120):
    end = time.time() + seconds
    while time.time() < end:
        if gpus_free():
            return True
        time.sleep(2)
    return False


# ---- the cases -------------------------------------------------------------------------------------------------------

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                    "metric": {"type": "boolean"}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "run_shell", "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]
WRITE_TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Write a text file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages, **kw):
    body = {"model": MODEL, "messages": messages, "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": 120}
    body.update(kw)
    return body


def long_text(target_chars):
    parts = []
    size = 0
    for path in sorted((REPO / "docs").glob("*.md")) + sorted((REPO / "docs/rtx6000").glob("*.md")):
        text = path.read_text(errors="replace")
        parts.append(f"=== {path.name} ===\n{text}")
        size += len(text)
        if size >= target_chars:
            break
    text = "\n".join(parts)
    while len(text) < target_chars:
        text += "\n" + text
    return text[:target_chars]


def pictures_for_cases():
    """deterministic test pictures as data URLs: text on white (PNG, JPEG, WebP), two solid colours, a JPEG stored turned (EXIF orientation 6)"""
    import base64
    import io
    from PIL import Image, ImageDraw, ImageFont
    def url(im, fmt, mime, **kw):
        buf = io.BytesIO()
        im.save(buf, fmt, **kw)
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()
    def text_image(text):
        im = Image.new("RGB", (640, 240), "white")
        ImageDraw.Draw(im).text((30, 70), text, fill="black", font=ImageFont.load_default(size=88))
        return im
    out = {"png": url(text_image("STRATA 7431"), "PNG", "image/png"),
           "jpeg": url(text_image("STRATA 7431"), "JPEG", "image/jpeg", quality=92),
           "webp": url(text_image("STRATA 7431"), "WEBP", "image/webp", lossless=True),
           "red": url(Image.new("RGB", (256, 256), (220, 20, 20)), "PNG", "image/png"),
           "blue": url(Image.new("RGB", (256, 256), (20, 20, 220)), "PNG", "image/png"),
           "other": url(text_image("ZEBRA 9052"), "PNG", "image/png")}
    exif = Image.Exif()
    exif[0x0112] = 6
    turned = text_image("STRATA 7431").rotate(90, expand=True)         # stored turned; orientation 6 says "turn it back"
    out["exif"] = url(turned, "JPEG", "image/jpeg", quality=92, exif=exif)
    return out


def picture_cases(add):
    p = pictures_for_cases()
    def user(text, *urls):
        return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in urls] + [{"type": "text", "text": text}]}
    ask = "What is written in the image? Answer with the text only."
    add("picture-png", chat([user(ask, p["png"])], max_tokens=24, **NO_THINK))
    add("picture-png-stream", chat([user(ask, p["png"])], max_tokens=24, stream=True, stream_options={"include_usage": True}, **NO_THINK), stream=True)
    add("picture-png-again", chat([user(ask, p["png"])], max_tokens=24, **NO_THINK))        # the reader's cache and the engine's checkpoint
    add("picture-jpeg", chat([user(ask, p["jpeg"])], max_tokens=24, **NO_THINK))
    add("picture-webp", chat([user(ask, p["webp"])], max_tokens=24, **NO_THINK))             # Pillow: converted to PNG
    add("picture-exif-turned", chat([user(ask, p["exif"])], max_tokens=24, **NO_THINK))      # Pillow: turned upright
    add("picture-two", chat([user("Name the colour of each square, in order, comma separated.", p["red"], p["blue"])], max_tokens=20, **NO_THINK))
    add("picture-thinking", chat([user(ask, p["png"])], max_tokens=900))
    add("picture-followup", chat([user(ask, p["png"]),
                                  {"role": "assistant", "content": "STRATA 7431"},
                                  {"role": "user", "content": "Now say only the word DONE."}], max_tokens=10, **NO_THINK))
    add("picture-second-then-first", chat([user(ask, p["other"]), {"role": "assistant", "content": "ZEBRA 9052"},
                                           user("And this one?", p["png"])], max_tokens=24, **NO_THINK))
    add("picture-tool-result", chat([
        {"role": "user", "content": "Read the file chart.png and tell me what it says."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"cmd": "cat chart.png"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "image_url", "image_url": {"url": p["png"]}}]},
    ], tools=TOOLS, max_tokens=40, **NO_THINK))
    add("picture-tool-result-broken", chat([
        {"role": "user", "content": "Read the file chart.png and tell me what it says."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"cmd": "cat chart.png"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
    ], tools=TOOLS, max_tokens=40, **NO_THINK))
    add("picture-broken-user", chat([user(ask, "data:image/png;base64,AAAA")], max_tokens=8, **NO_THINK))
    add("picture-bad-base64", chat([user(ask, "data:image/png;base64,iVBOR")], max_tokens=8, **NO_THINK))
    add("picture-not-an-image", chat([user(ask, "data:text/plain;base64,aGVsbG8gd29ybGQ=")], max_tokens=8, **NO_THINK))
    add("picture-no-source", chat([user(ask, "not a url")], max_tokens=8, **NO_THINK))
    add("picture-literal-pad", chat([{"role": "user", "content": "Repeat this exactly: <|vision_start|><|image_pad|><|vision_end|> done"}], max_tokens=30, **NO_THINK))


def build_cases(pictures=False):
    long = long_text(110_000)
    cases = []

    def add(name, body, stream=False, **extra):
        cases.append({"name": name, "body": body, "stream": stream, **extra})

    add("plain", chat([{"role": "user", "content": "In one sentence: what is a hash table?"}], **NO_THINK))
    add("plain-stream", chat([{"role": "user", "content": "In one sentence: what is a hash table?"}], stream=True,
                             stream_options={"include_usage": True}, **NO_THINK), stream=True)
    add("thinking", chat([{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                         max_tokens=700))
    add("thinking-stream", chat([{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                max_tokens=700, stream=True, stream_options={"include_usage": True}), stream=True)
    add("system-prompt", chat([{"role": "system", "content": "You answer in exactly three words."},
                               {"role": "user", "content": "Describe the sea."}], **NO_THINK))
    add("unicode", chat([{"role": "user", "content": "Repeat exactly: café 你好 🧪 naïve — done"}], **NO_THINK))
    add("stop-string", chat([{"role": "user", "content": "Count from 1 to 20, comma separated."}], stop=["7"],
                            **NO_THINK))
    add("tool-call", chat([{"role": "user", "content": "What is the weather in Paris for 3 days, in metric?"}],
                          tools=TOOLS, max_tokens=400, **NO_THINK))
    add("tool-call-stream", chat([{"role": "user", "content": "Run the shell command `ls -la /tmp`."}], tools=TOOLS,
                                 max_tokens=400, stream=True, stream_options={"include_usage": True}, **NO_THINK),
        stream=True)
    add("tool-loop", chat([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 1})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Paris: 14C, light rain."},
    ], tools=TOOLS, **NO_THINK))
    add("tool-big-write-stream", chat([{"role": "user", "content": "Write a Python module with six small, documented functions for working with "
                                       "temperatures (convert, average, min, max, format, parse) and save it with write_file as temps.py."}],
                                      tools=WRITE_TOOLS, max_tokens=1400, stream=True, stream_options={"include_usage": True}, **NO_THINK),
        stream=True)
    add("tool-big-write-json", chat([{"role": "user", "content": "Write a Python module with six small, documented functions for working with "
                                      "temperatures (convert, average, min, max, format, parse) and save it with write_file as temps.py."}],
                                     tools=WRITE_TOOLS, max_tokens=1400, **NO_THINK))
    add("tool-history-undeclared", chat([
        {"role": "user", "content": "Check the weather in Oslo."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": json.dumps({"city": "Oslo"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Oslo: -2C, snow."},
        {"role": "assistant", "content": "It is -2C and snowing in Oslo."},
        {"role": "user", "content": "Now check the weather in Rome with the same tool."},
    ], tools=[TOOLS[1]], max_tokens=300, **NO_THINK))
    add("stop-string-stream", chat([{"role": "user", "content": "Count from 1 to 20, comma separated."}], stop=["12"], stream=True,
                                   stream_options={"include_usage": True}, **NO_THINK), stream=True)
    add("tool-thinking", chat([{"role": "user", "content": "Use a tool to list /tmp."}], tools=TOOLS, max_tokens=900))
    add("logprobs", chat([{"role": "user", "content": "Say hello."}], logprobs=True, top_logprobs=3, max_tokens=6,
                         **NO_THINK))
    add("long-30k", chat([{"role": "user", "content": long[:100_000] + "\n\nQuestion: name the first file title above in one line."}],
                         max_tokens=40, **NO_THINK))
    add("long-30k-next", chat([{"role": "user", "content": long[:100_000] + "\n\nQuestion: name the first file title above in one line."},
                               {"role": "assistant", "content": "ok"},
                               {"role": "user", "content": "And now say only the word DONE."}], max_tokens=10, **NO_THINK))
    add("max-tokens-cut", chat([{"role": "user", "content": "Write a long essay about the sea."}], max_tokens=7,
                               **NO_THINK))
    add("overflow", chat([{"role": "user", "content": long_text(1_100_000)}], max_tokens=10, **NO_THINK))
    if pictures:
        picture_cases(add)
    return cases


def parse_sse(raw):
    content, reasoning, calls, finish, usage, chunks = [], [], {}, None, None, 0
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        chunks += 1
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call.get("index", 0), {"name": "", "args": ""})
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["args"] += function.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return {"content": "".join(content), "reasoning": "".join(reasoning),
            "calls": [(c["name"], c["args"]) for _, c in sorted(calls.items())], "finish": finish,
            "usage": usage, "chunks": chunks}


def summarise(status, body, stream):
    if status != 200:
        try:
            error = json.loads(body)
            error = error.get("error", error)
            return {"status": status, "error": (error.get("type"), error.get("code"),
                                                  str(error.get("message"))[:200])}
        except Exception:
            return {"status": status, "error": ("raw", None, body[:200].decode("utf-8", "replace"))}
    if stream:
        out = parse_sse(body)
    else:
        message = json.loads(body)["choices"][0]
        data = json.loads(body)
        msg = message.get("message") or {}
        out = {"content": msg.get("content") or "",
               "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
               "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []],
               "finish": message.get("finish_reason"), "usage": data.get("usage"),
               "logprobs": bool(message.get("logprobs"))}
        if message.get("logprobs"):
            out["logprob_tokens"] = [e.get("token") for e in (message["logprobs"].get("content") or [])]
    out["status"] = status
    return out


def run_case(base, case):
    started = time.time()
    first = {}
    if case["stream"]:
        request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(case["body"]).encode(),
                                         method="POST")
        request.add_header("Authorization", "Bearer " + KEY)
        request.add_header("Content-Type", "application/json")
        chunks = []
        try:
            with OPENER.open(request, timeout=900) as response:
                status = response.status
                while True:
                    line = response.readline()
                    if not line:
                        break
                    if line.startswith(b"data:") and "ttft" not in first and b'"content"' in line:
                        first["ttft"] = time.time() - started
                    chunks.append(line)
            body = b"".join(chunks)
        except urllib.error.HTTPError as error:
            status, body = error.code, error.read()
    else:
        status, _, body = http("POST", base + "/v1/chat/completions", case["body"])
    result = summarise(status, body, case["stream"])
    result["seconds"] = round(time.time() - started, 3)
    if "ttft" in first:
        result["ttft"] = round(first["ttft"], 3)
    return result


def run_cancel(base):
    """read a few chunks of a long stream, hang up, then a plain request must still be answered"""
    body = chat([{"role": "user", "content": "Write a very long story about a lighthouse."}], max_tokens=1500,
                stream=True, **NO_THINK)
    request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST")
    request.add_header("Authorization", "Bearer " + KEY)
    request.add_header("Content-Type", "application/json")
    seen = 0
    with OPENER.open(request, timeout=300) as response:
        while seen < 8:
            if response.readline().startswith(b"data:"):
                seen += 1
    time.sleep(0.5)
    started = time.time()
    status, _, raw = http("POST", base + "/v1/chat/completions",
                          chat([{"role": "user", "content": "Say OK."}], max_tokens=8, **NO_THINK), timeout=300)
    out = summarise(status, raw, False)
    out["after_cancel_seconds"] = round(time.time() - started, 3)
    return out


def run_concurrent(base):
    results = {}

    def one(tag, text):
        status, _, raw = http("POST", base + "/v1/chat/completions",
                              chat([{"role": "user", "content": text}], max_tokens=30, **NO_THINK), timeout=600)
        results[tag] = summarise(status, raw, False)

    threads = [threading.Thread(target=one, args=(tag, text)) for tag, text in
               (("a", "Name one colour."), ("b", "Name one animal."))]
    started = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    results["seconds"] = round(time.time() - started, 3)
    return results


def run_routes(base):
    out = {}
    for path in ("/health", "/v1/models", "/v1/models/" + MODEL):
        status, headers, body = http("GET", base + path, timeout=10)
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        out[path] = {"status": status, "keys": sorted(parsed) if isinstance(parsed, dict) else None,
                     "model_ids": [m.get("id") for m in parsed.get("data", [])] if isinstance(parsed, dict) and "data" in parsed else None}
    status, _, body = http("POST", base + "/v1/chat/completions", b"{not json")
    out["bad-json"] = {"status": status}
    status, _, body = http("POST", base + "/v1/chat/completions", {"model": MODEL})
    out["no-messages"] = {"status": status}
    status, _, body = http("GET", base + "/nope")
    out["unknown-route"] = {"status": status}
    return out


# ---- the arms ---------------------------------------------------------------------------------------------------------


class Arm:
    def __init__(self, name, workdir):
        self.name, self.workdir, self.proc = name, workdir, None
        self.port = {"python": 8097, "rust": 8098}[name]
        self.base = f"http://127.0.0.1:{self.port}"

    def start(self):
        w = self.workdir
        w.mkdir(parents=True, exist_ok=True)
        (w / "seamless").mkdir(exist_ok=True)
        engine_env = dict(os.environ, **ENGINE_ENV)
        engine_env.pop("STRATA_API_KEY", None)
        log_file = open(w / "server.log", "wb")
        if self.name == "python":
            config = json.loads((PROD / "config/q6-144k.json").read_text())
            if not PICTURES:
                config.pop("vision", None)
            config["exe"] = os.environ.get("STRATA_WM_BIN") or str(PROD / "bin/strata-wm")
            config["args"] = [a for a in config["args"]]
            config["log"] = str(w / "engine.log")
            config["port"] = self.port
            config["cwd"] = str(PROD)
            (w / "config.json").write_text(json.dumps(config, indent=1))
            env = dict(engine_env, HOME=str(STAGE / "home"), XDG_CONFIG_HOME=str(STAGE / "home/.config"),
                       STRATA_KEEP_LEFTOVERS="1", STRATA_OOMD_ROOM="0", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONUNBUFFERED="1", STRATA_SEAMLESS_DIR=str(w / "seamless"))
            cmd = ["flock", "--nonblock", "--no-fork", str(DATA / "gpu.lock"), str(STAGE / "venv/bin/python"),
                   "serve/server.py", "--engine", "strata", "--config", str(w / "config.json"),
                   "--host", "127.0.0.1", "--port", str(self.port)]
            self.proc = subprocess.Popen(cmd, cwd=STAGE / "terminal", env=env, stdout=log_file, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        else:
            binary = Path(os.environ.get("STRATA_API_BIN", REPO / "crates/strata-api/target/release/strata-api"))
            env = dict(engine_env, STRATA_API_KEY=KEY, STRATA_API_TOKENIZER=str(PROD / "pack/tokenizer"),
                       STRATA_SEAMLESS_DIR=str(w / "seamless"))
            if PICTURES:
                vision = json.loads((PROD / "config/q6-144k.json").read_text())["vision"]
                (w / "vision.json").write_text(json.dumps({"vision": vision}))
                env["STRATA_API_VISION"] = str(w / "vision.json")
                env["STRATA_API_PYTHON"] = str(PROD / "venv/bin/python")      # Pillow, for WebP and turned JPEGs
            cmd = ["flock", "--nonblock", "--no-fork", str(DATA / "gpu.lock"), str(binary), f"127.0.0.1:{self.port}",
                   MODEL, "--", os.environ.get("STRATA_WM_BIN") or str(PROD / "bin/strata-wm")] + ENGINE_ARGS
            self.proc = subprocess.Popen(cmd, cwd=PROD, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        began = time.time()
        if not wait_health(self.base, 600):
            raise RuntimeError(f"{self.name}: not healthy; see {self.workdir / 'server.log'}")
        return round(time.time() - began, 1)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        # the engine child can outlive a hard-killed parent: it is ours, found by the staging log path or our port
        wait_gpus_free(90)

    def run(self, cases):
        out = {"start_seconds": None, "cases": {}}
        warm = chat([{"role": "user", "content": "Hi"}], max_tokens=4, **NO_THINK)
        http("POST", self.base + "/v1/chat/completions", warm, timeout=600)
        for case in cases:
            log(f"[{self.name}] {case['name']}")
            try:
                out["cases"][case["name"]] = run_case(self.base, case)
            except Exception as error:
                out["cases"][case["name"]] = {"exception": repr(error)}
        for name, fn in (("cancel", run_cancel), ("concurrent", run_concurrent), ("routes", run_routes)):
            log(f"[{self.name}] {name}")
            try:
                out["cases"][name] = fn(self.base)
            except Exception as error:
                out["cases"][name] = {"exception": repr(error)}
        return out


def compare(a, b):
    rows = []
    for name in a["cases"]:
        x, y = a["cases"][name], b["cases"].get(name)
        same = None
        if y is not None:
            # a Pillow message names the object's address (`<_io.BytesIO object at 0x79e9bfd23650>`): different in every process
            strip = lambda r: json.loads(re.sub(r"0x[0-9a-f]{6,}", "0xADDR", json.dumps({k: v for k, v in r.items() if k not in
                                                      ("seconds", "ttft", "chunks", "after_cancel_seconds")},
                                                     default=str))) if isinstance(r, dict) else r
            if name == "routes":
                same = {k: strip(x[k]) == strip(y[k]) for k in x if isinstance(x[k], dict)}
            elif name == "concurrent":
                same = all(strip(x[k]) == strip(y[k]) for k in ("a", "b"))
            else:
                same = strip(x) == strip(y)
        rows.append((name, same))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="python,rust")
    ap.add_argument("--keep-production-down", action="store_true")
    ap.add_argument("--only", default="", help="comma list of case names")
    ap.add_argument("--pictures", action="store_true", help="vision on in both arms, plus the picture cases")
    ap.add_argument("--work", default="", help="directory for server logs and seamless state (kept out of the repo)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    global PICTURES
    PICTURES = args.pictures
    cases = build_cases(PICTURES)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["name"] in wanted]
    status = sh(["sudo", "-n", "llama-ctl", "status"]).stdout
    log("llama-ctl: " + status.splitlines()[0] if status else "llama-ctl: no output")
    was_up = is_up("http://127.0.0.1:8080/health")
    results = {}
    try:
        if was_up:
            log("stopping production")
            sh(["sudo", "-n", "llama-ctl", "use", "off"])
        if not wait_gpus_free(180):
            raise RuntimeError("GPUs not free after stopping production")
        for name in args.arms.split(","):
            arm = Arm(name, Path(args.work or out / "work") / name)
            try:
                began = arm.start()
                log(f"[{name}] healthy after {began}s")
                results[name] = arm.run(cases)
                results[name]["start_seconds"] = began
            except Exception as error:
                results[name] = {"error": repr(error)}
                log(f"[{name}] FAILED: {error!r}")
            finally:
                arm.stop()
            (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    finally:
        if was_up and not args.keep_production_down:
            log("restoring production")
            log(sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"]).stdout[-300:])
            ok = wait_health("http://127.0.0.1:8080", 600)
            log(f"production health: {ok}")
    if "python" in results and "rust" in results and "cases" in results["python"] and "cases" in results["rust"]:
        rows = compare(results["python"], results["rust"])
        lines = []
        for name, same in rows:
            lines.append(f"{'EQUAL' if same is True else 'DIFF ' if same is False else str(same):6} {name}")
            if same is not True:
                lines.append("    python: " + json.dumps(results["python"]["cases"][name], default=str)[:700])
                lines.append("    rust:   " + json.dumps(results["rust"]["cases"].get(name), default=str)[:700])
        lines.append("")
        for name in ("python", "rust"):
            lines.append(f"{name}: start {results[name]['start_seconds']} s")
            for case in results[name]["cases"]:
                r = results[name]["cases"][case]
                if isinstance(r, dict) and "seconds" in r:
                    lines.append(f"   {case:20} {r['seconds']:8.2f} s  ttft {r.get('ttft', '-')}  usage {(r.get('usage') or {}).get('prompt_tokens')}/{(r.get('usage') or {}).get('completion_tokens')}")
        (out / "summary.txt").write_text("\n".join(lines))
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
