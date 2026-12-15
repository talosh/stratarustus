#!/usr/bin/env python3
"""Driver for `strata-wm --serve` over its line protocol (ids in, ids out; see crates/strata-wm/src/serve.rs).

    with Engine(extra_args=[...], env={...}) as en:
        r = en.gen(ids, max_new=32)        # dict: tokens, done (fields), resume, pp, wall_s, ttft_s
        en.stop_after(seconds)              # send STOP from a timer (cancellation tests)

Engine stderr goes to <log>; `en.log_tail()` returns lines appended since the last call.
"""
import os
import subprocess
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MD = os.environ.get("MD", "")  # model directory (host-specific: set MD)
WEIGHTS = [f"{MD}/trunk40-UD-Q6_K_XL.gguf", f"{MD}/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]
LOCK = os.environ.get("GPU_LOCK", "")  # host-specific: set GPU_LOCK


class Engine:
    def __init__(self, exe=None, max_context=40000, extra_args=(), env=None, log="/dev/null", lock=True):
        if not MD:
            raise RuntimeError("set MD to the model directory (trunk40-UD-Q6_K_XL.gguf and the PLE shard)")
        if lock and not LOCK:
            raise RuntimeError("set GPU_LOCK to the GPU lock file (every engine start runs under flock on it)")
        exe = exe or os.path.join(ROOT, "target/release/strata-wm")
        e = dict(os.environ)
        e.update({"WM_Q8_PLANES": "1", "WM_GRAPH": "1"})
        e.update(env or {})
        cmd = [exe, "--serve", "--gpus", "0,1", "--max-context", str(max_context), *extra_args, *WEIGHTS]
        if lock:
            cmd = ["nice", "flock", LOCK, *cmd]
        self.logf = open(log, "a+") if log != "/dev/null" else None
        self.log_path = log
        self._log_pos = 0
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.logf or subprocess.DEVNULL, text=True, bufsize=1, env=e)
        self.ready = None
        t0 = time.time()
        for line in self.p.stdout:
            if line.startswith("READY"):
                self.ready = line.split()
                break
        if not self.ready:
            raise RuntimeError("engine exited before READY")
        self.load_s = time.time() - t0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write("QUIT\n")
                self.p.stdin.flush()
            except BrokenPipeError:
                pass
            self.p.wait(timeout=120)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def stop_after(self, seconds):
        threading.Timer(seconds, lambda: self.send("STOP")).start()

    def gen(self, ids, max_new=32, opts=""):
        t0 = time.time()
        self.send(f"GEN {max_new} {opts + ' ' if opts else ''}{','.join(map(str, ids))}")
        toks, pp, resume, ttft, err, lps = [], [], None, None, None, []
        for line in self.p.stdout:
            w = line.split()
            if not w:
                continue
            if w[0] == "T":
                if ttft is None:
                    ttft = time.time() - t0
                toks.append(int(w[1]))
            elif w[0] == "LP":
                lps.append(line.strip())
            elif w[0] == "PP":
                pp.append([float(x) for x in w[1:]])
            elif w[0] == "RESUME":
                resume = int(w[1])
            elif w[0] == "ERR":
                err = line.strip()
                break
            elif w[0] == "DONE":
                return {"tokens": toks, "lps": lps, "done": w[1:], "resume": resume, "pp": pp, "wall_s": time.time() - t0, "ttft_s": ttft, "err": None}
        return {"tokens": toks, "done": None, "resume": resume, "pp": pp, "wall_s": time.time() - t0, "ttft_s": ttft, "err": err or "engine exited"}

    def log_tail(self):
        if not self.logf:
            return []
        self.logf.flush()
        with open(self.log_path) as f:
            f.seek(self._log_pos)
            s = f.read()
            self._log_pos = f.tell()
        return s.splitlines()
