#!/usr/bin/env python3
"""Reference-engine benchmark runner (M0.1 / M0.5). Offline tooling; run it with upstream/.venv/bin/python.

  run.py --config bench/configs/ref-q6-2x.json --suite smoke --out bench/runs/<id>/<arm> [--exe PATH]

For every arm it:
  1. writes a resolved server config (exe, port 8091, log, bench API key) to <out>/config.json;
  2. starts the upstream server (upstream/strata/terminal/serve/server.py) and waits for /health;
  3. runs the cases of the suite. Each request is streamed: TTFT and the gaps between chunks
     come from client clocks; prompt and decode t/s come from the server's llama.cpp-style
     `timings`, when present;
  4. samples GPU memory, util, clocks, temperature and power every 2 s, and the engine's VmHWM;
  5. stops the server and waits until both GPUs are free again.

Outputs: <out>/results.jsonl (one record per request, including the full reply text, so greedy
outputs can be compared across engines), <out>/gpu.csv, <out>/meta.json, <out>/server.out.

Every prompt starts with a salt (arm + case + rep), so no prefix cache can serve it.
The corpus is the pinned upstream checkout (docs + engine source), which keeps prompts reproducible.
"""
import argparse, json, os, re, signal, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UP = os.path.join(ROOT, "upstream", "strata")
PORT = 8091
KEY = "bench-local"            # key for the private bench server only; not a credential
URL = f"http://127.0.0.1:{PORT}"

# ------------------------------------------------------------------ corpus
DOC_FILES = ["docs/HOW_IT_WORKS.md", "docs/DETAILS.md", "docs/QWEN4_35B.md", "docs/OLDER_GPUS.md",
             "docs/QUANTS.md", "docs/SOURCE_INSTALL.md", "docs/MULTI_GPU.md", "docs/TROUBLESHOOTING.md"]
CODE_DIRS = ["engine/src/q4lite", "engine/src/core", "engine/src/prefill", "engine/src/kernels"]


def _corpus(kind, chars):
    paths = []
    if kind == "doc":
        paths = [os.path.join(UP, p) for p in DOC_FILES if os.path.exists(os.path.join(UP, p))]
        paths += sorted(os.path.join(UP, "docs", f) for f in os.listdir(os.path.join(UP, "docs")) if f.endswith(".md"))
    else:
        for d in CODE_DIRS:
            for f in sorted(os.listdir(os.path.join(UP, d))):
                if f.endswith((".cu", ".cpp", ".hpp", ".cuh", ".h")):
                    paths.append(os.path.join(UP, d, f))
    buf, n, seen = [], 0, set()
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        t = open(p, encoding="utf-8", errors="replace").read()
        buf.append(f"\n\n===== FILE {os.path.relpath(p, UP)} =====\n\n{t}")
        n += len(t)
        if n >= chars:
            break
    return "".join(buf)[:chars]


_CACHE = {}


def corpus(kind, chars):
    k = (kind, chars)
    if k not in _CACHE:
        _CACHE[k] = _corpus(kind, chars)
    return _CACHE[k]


def long_prompt(kind, tokens, salt):
    # chars per token, checked against the server's prompt_n: docs ~3.3 (m0-smoke doc8k), engine source ~2.86
    # (m0-baseline prefill32k: 108134 chars -> 37830 tokens). The 256K case must stay under --max-context 262144.
    chars = int(tokens * (2.86 if kind == "code" else 3.3))
    q = ("Summarise the material above in five bullet points." if kind == "doc"
         else "Explain at a high level what the code above does, then name three functions and their roles.")
    return [{"role": "user", "content": f"[run {salt}]\n{corpus(kind, chars)}\n\n{q}"}]


def short(text, salt):
    return [{"role": "user", "content": f"[run {salt}] {text}"}]


SMOKE = [  # (case, messages builder, max_tokens) - greedy, used for engine-vs-engine output comparison
    ("primes", lambda s: short("Name three prime numbers and explain in one sentence why each is prime.", s), 256),
    ("hash", lambda s: short("Explain how a hash table finds a value, including collisions, with one small example.", s), 384),
    ("code", lambda s: short("Write a Python function that parses an nginx access log line into a dataclass, "
                             "with type hints and a docstring. Code only.", s), 384),
    ("doc8k", lambda s: long_prompt("doc", 8000, s), 192),
]

PREFILL_LENGTHS = [512, 2048, 8192, 32768, 65536, 131072, 258048]   # top case 252K: headroom under the 262144-token context
SUITE = (
    # cold prefill sweep (short decode so prefill dominates)
    [(f"prefill{n//1024 or n}{'k' if n >= 1024 else ''}", (lambda n: lambda s: long_prompt("code", n, s))(n), 32)
     for n in PREFILL_LENGTHS]
    # decode length sweep at short context
    + [(f"decode{n}", (lambda n: lambda s: short(
        "Write a detailed technical essay on how CPU caches work: levels, lines, associativity, coherence, "
        "prefetching, and how they shape software performance. Use examples.", s))(n), n) for n in (128, 512, 2048)]
    # decode at existing context
    + [(f"decode512@{n//1024}k", (lambda n: lambda s: long_prompt("doc", n, s))(n), 512) for n in (8192, 32768)]
    # workload mix
    + [("code", lambda s: short("Implement an LRU cache in Rust with generic keys and values, O(1) get/put, "
                                 "and unit tests.", s), 768),
       ("reason", lambda s: short("A train leaves at 14:05 at 80 km/h; another leaves the same station at 14:35 "
                                   "at 110 km/h on the same track. When and where does the second catch up? "
                                   "Show the reasoning.", s), 768),
       ("json", lambda s: short("Return a JSON array of 12 objects describing fictional servers with fields "
                                 "name, cpu_cores, ram_gb, disks (array), and role. JSON only.", s), 768)]
)
SUITES = {"smoke": SMOKE, "suite": SUITE}


# ------------------------------------------------------------------ server control
DETERMINISTIC_ENV = {"STRATA_IQ_MT_MIN": "1", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_ROUTE_TAIL_SKIP": "0"}
DETERMINISTIC_ARGS = ["--prompt-cache", "0", "--adapt-swaps", "0", "--pcie-frac", "0"]   # docs/OLDER_GPUS.md (P40)


def resolved_config(base, out, exe=None, env=(), args=(), deterministic=False):
    c = json.loads(os.path.expandvars(open(base).read()))  # configs use $REPO / $STRATA_DATA / $SSD_DATA placeholders
    c.setdefault("env", {})
    if deterministic:
        c["env"].update(DETERMINISTIC_ENV)
        c["args"] = c["args"] + DETERMINISTIC_ARGS
    for kv in env:
        k, v = kv.split("=", 1)
        c["env"][k] = v
    c["args"] = c["args"] + list(args)
    c.update(port=PORT, api_key=KEY, log=os.path.join(out, "engine.log"), open_browser=False)
    if exe:
        c["exe"] = exe
    for k in [k for k in c if k.startswith("_")]:
        c.pop(k)
    p = os.path.join(out, "config.json")
    json.dump(c, open(p, "w"), indent=1)
    return p, c


def health():
    try:
        req = urllib.request.Request(URL + "/health", headers={"Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def gpu_busy():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split()
    return [int(x) for x in o if int(x) > 300]


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.f = open(path, "w")
        self.stop = threading.Event()
        self.f.write("t,gpu,mem_mib,util,sm_mhz,mem_mhz,temp_c,power_w,pcie_gen\n")

    def run(self):
        q = "index,memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current"
        while not self.stop.is_set():
            o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout
            t = time.time()
            for line in o.strip().splitlines():
                self.f.write(f"{t:.1f}," + ",".join(x.strip() for x in line.split(",")) + "\n")
            self.f.flush()
            self.stop.wait(2)


def engine_hwm_kib(exe):
    best = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.readlink(f"/proc/{pid}/exe") != os.path.realpath(exe):
                continue
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmHWM:"):
                    best = max(best, int(line.split()[1]))
        except OSError:
            continue
    return best


# ------------------------------------------------------------------ requests
def stream(messages, max_tokens, timeout=7200):
    body = {"model": "strata", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.time()
    chunks, text, reasoning, usage, timings, finish = [], [], [], None, None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                c, rc = delta.get("content"), delta.get("reasoning_content")
                if c or rc:
                    chunks.append(time.time() - t0)
                    if c:
                        text.append(c)
                    if rc:
                        reasoning.append(rc)
                finish = ch.get("finish_reason") or finish
    wall = time.time() - t0
    return dict(wall_s=wall, chunk_t=chunks, content="".join(text), reasoning="".join(reasoning),
                usage=usage, timings=timings, finish=finish)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarise(rec, r):
    tm, u = r["timings"] or {}, r["usage"] or {}
    # Tokens arrive in bursts, one per verify window (several tokens within ~0.1 ms). Only gaps > 1 ms are
    # window-to-window gaps; the per-token rate comes from the server timings.
    gaps = [b - a for a, b in zip(r["chunk_t"], r["chunk_t"][1:]) if b - a > 1e-3]
    ntok = u.get("completion_tokens") or tm.get("predicted_n")
    gen_s = (r["chunk_t"][-1] - r["chunk_t"][0]) if len(r["chunk_t"]) > 1 else None
    rec.update(
        ok=True, wall_s=round(r["wall_s"], 3), ttft_s=round(r["chunk_t"][0], 3) if r["chunk_t"] else None,
        prompt_tokens=u.get("prompt_tokens") or tm.get("prompt_n"), completion_tokens=ntok,
        cache_n=tm.get("cache_n"), prefill_tps=tm.get("prompt_per_second"), decode_tps=tm.get("predicted_per_second"),
        client_decode_tps=round((ntok - 1) / gen_s, 2) if ntok and gen_s else None,
        chunks=len(r["chunk_t"]), windows=len(gaps) + 1 if r["chunk_t"] else 0, gap_p50_ms=round(1000 * pct(gaps, 50), 2) if gaps else None,
        gap_p99_ms=round(1000 * pct(gaps, 99), 2) if gaps else None,
        draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted"), finish=r["finish"],
        content=r["content"], reasoning=r["reasoning"])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="smoke", choices=sorted(SUITES))
    ap.add_argument("--exe")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--cases", help="comma-separated case-name filter (regex)")
    ap.add_argument("--max-prefill", type=int, default=262144, help="skip prefill cases above this many tokens")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE added to the server config env")
    ap.add_argument("--arg", action="append", default=[], help="extra engine arg (repeat; use --arg=--flag)")
    ap.add_argument("--deterministic", action="store_true", help="upstream's byte-reproducible settings")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    cfg_path, cfg = resolved_config(a.config, out, a.exe, a.env, a.arg, a.deterministic)
    if health():
        sys.exit(f"port {PORT} already serving")
    if gpu_busy():
        sys.exit(f"GPUs busy: {gpu_busy()} MiB used")
    srv = os.path.join(UP, "terminal", "serve", "server.py")
    py = os.path.join(ROOT, "upstream", ".venv", "bin", "python")
    meta = dict(argv=sys.argv, config=cfg_path, exe=cfg["exe"], suite=a.suite, reps=a.reps, started=time.time(),
                upstream=subprocess.run(["git", "-C", UP, "describe", "--tags", "--always", "--dirty"],
                                        capture_output=True, text=True).stdout.strip())
    sampler = Sampler(os.path.join(out, "gpu.csv"))
    sampler.start()
    t0 = time.time()
    so = open(os.path.join(out, "server.out"), "w")
    p = subprocess.Popen([py, srv, "--engine", "strata", "--config", cfg_path, "--port", str(PORT)],
                         cwd=os.path.join(UP, "terminal"), stdout=so, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while not health():
            if p.poll() is not None:
                raise SystemExit(f"server exited rc={p.returncode}; see {out}/server.out")
            if time.time() - t0 > 3600:
                raise SystemExit("server not healthy after 1 h")
            time.sleep(2)
        meta["load_s"] = round(time.time() - t0, 1)
        print(f"server up after {meta['load_s']} s", flush=True)
        cases = SUITES[a.suite]
        if a.cases:
            cases = [c for c in cases if re.search(a.cases, c[0])]
        cases = [c for c in cases if not (c[0].startswith("prefill") and
                                          PREFILL_LENGTHS[[f"prefill{n//1024 or n}{'k' if n >= 1024 else ''}"
                                                           for n in PREFILL_LENGTHS].index(c[0])] > a.max_prefill)]
        arm = os.path.basename(out)
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            for rep in range(a.reps):
                for name, build, max_tokens in cases:
                    rec = dict(arm=arm, case=name, rep=rep, max_tokens=max_tokens, t=time.time())
                    try:
                        summarise(rec, stream(build(f"{arm}-{name}-{rep}" if a.suite != "smoke" else name),
                                              max_tokens))
                    except Exception as e:  # noqa: BLE001 - a failed request is a result
                        rec.update(ok=False, error=repr(e)[:500])
                    rec["engine_hwm_gib"] = round(engine_hwm_kib(cfg["exe"]) / 2**20, 2)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"  {name:14s} rep{rep} ok={rec.get('ok')} prompt={rec.get('prompt_tokens')} "
                          f"pf={rec.get('prefill_tps')} t/s dec={rec.get('decode_tps')} t/s "
                          f"ttft={rec.get('ttft_s')}s gap50={rec.get('gap_p50_ms')}ms gap99={rec.get('gap_p99_ms')}ms "
                          f"gen={rec.get('completion_tokens')}", flush=True)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        for _ in range(120):
            if not gpu_busy():
                break
            time.sleep(2)
        sampler.stop.set()
        meta["ended"] = time.time()
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
