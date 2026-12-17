#!/usr/bin/env python3
"""SC-3: background sessions in `strata-wm --serve` (docs/SEAMLESS_COMPACTION.md), on the real model.

usage: bg_test.py <strata-wm> <trunk.gguf> <ple.gguf> <out.json> [--ctx N] [--only a,b] [--fault create|slice]
Fixtures: token files in $FX (default /nvme/stratarustus-data/ctx): src/src-8k.tokens, mix-8k.tokens, mix-32k.tokens.

Checks (greedy throughout, so every comparison is exact):
  parity    a background-built session adopted by GEN gives the ids of a cold foreground run of the same prompt
  bggen     a background generation gives the ids of a foreground generation of the same prompt
  isolate   the foreground's ids do not change while a background job runs, and its speed and gaps are measured
  catchup   a second prefill job that extends the first reuses its session (JACK reused > 0), then GEN adopts it
  stop      JSTOP ends a job; the foreground goes on
  memory    device memory per card before, with a session, after trimming (JS free=)
  fault     with --fault: the job fails (JERR) and the foreground's ids stay those of a cold run

Verbose (BG_VERBOSE=1, on stderr): every command sent and every engine line except tokens (one line per 100), with
seconds since the start, and a heartbeat every 30 s while a check waits. Stall guard (BG_STALL_S, default 300): when
the engine prints nothing for that long, the test writes <out>.stall.txt (what it waited for, the last engine lines,
nvidia-smi, the engine's threads, a gdb backtrace when allowed), stops that engine and fails the check.
"""
import json, os, queue, shutil, subprocess, sys, threading, time

FX = os.environ.get("FX", "/nvme/stratarustus-data/ctx")


def tokens(path, a=0, b=None):
    v = [int(x) for x in open(path).read().strip().split(",")]
    return v[a:b]


VERBOSE = os.environ.get("BG_VERBOSE") == "1"
STALL_S = float(os.environ.get("BG_STALL_S", "300"))
T0 = time.monotonic()


def vlog(msg):
    if VERBOSE:
        print(f"[{time.monotonic() - T0:8.1f}s] {msg}", file=sys.stderr, flush=True)


def check(name):
    vlog(f"===== check {name}")


class Eng:
    def __init__(self, exe, trunk, ple, ctx, env):
        self.log_path = env.get("_LOG", "engine.log")
        self.recent = []
        self.ntok = 0
        self.p = subprocess.Popen([exe, "--serve", "--max-context", str(ctx), trunk, ple], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(env.pop("_LOG"), "w"), text=True, bufsize=1, env=env)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.info = self.until(lambda l: l.startswith("READY"), 900, what="READY (loading the model)", stall=900)[-1]

    def _read(self):
        for l in self.p.stdout:
            l = l.rstrip("\n")
            self.recent = (self.recent + [l[:200]])[-60:]
            if l.startswith("T "):
                self.ntok += 1
                if self.ntok % 100 == 0:
                    vlog(f"<  ... {self.ntok} tokens so far")
            elif not l.startswith("JT "):
                vlog(f"<  {l[:160]}")
            self.q.put((time.monotonic(), l))
        vlog(f"<  (the engine closed its output; exit code {self.p.poll()})")
        self.q.put((time.monotonic(), None))

    def send(self, s):
        w = s.split()
        n = len(w[-1].split(",")) if w else 0
        vlog("> " + (" ".join(x[:30] for x in w[:-1]) + f" <{n} ids>" if len(s) > 120 else s))
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, pred, timeout=1200, keep=None, what="a line", stall=None):
        """lines (with times in keep) until pred(line) holds for one"""
        out, end = [], time.monotonic() + timeout
        last = time.monotonic()
        while True:
            try:
                t, l = self.q.get(timeout=min(30.0, max(1.0, end - time.monotonic())))
            except queue.Empty:
                now = time.monotonic()
                vlog(f"   waiting for {what}: {now - last:.0f} s without output, engine {'running' if self.p.poll() is None else 'ended'}; "
                     f"last line: {self.recent[-1] if self.recent else '-'}")
                if now - last >= (stall or STALL_S) or now >= end:
                    self.stall(f"no engine output for {now - last:.0f} s while waiting for {what}")
                continue
            last = time.monotonic()
            if l is None:
                raise RuntimeError("the engine ended")
            out.append(l)
            if keep is not None:
                keep.append((t, l))
            if pred(l):
                return out

    def gen(self, ids, max_new, keys="", log=None):
        log = [] if log is None else log
        t0 = time.monotonic()
        self.send(f"GEN {max_new} {keys} " + ",".join(map(str, ids)))
        lines = self.until(lambda l: l.startswith("DONE ") or l.startswith("ERR"), keep=log, what=f"the end of GEN {max_new} ({len(ids)} prompt tokens)")
        toks = [(t, int(l.split()[1])) for t, l in log if l.startswith("T ")]
        resume = next((int(l.split()[1]) for l in lines if l.startswith("RESUME ")), 0)
        done = lines[-1].split()
        first = toks[0][0] if toks else None
        gaps = [b[0] - a[0] for a, b in zip(toks, toks[1:])]
        return {"ids": [x for _, x in toks], "resume": resume, "done": done, "ttft_s": (first - t0) if first else None,
                "gaps": gaps, "decode_tps": (len(toks) - 1) / (toks[-1][0] - first) if len(toks) > 2 else None,
                "jlines": [l for _, l in log if l.startswith("J")]}

    def stall(self, why):
        """write what is known about a stuck engine next to its log, stop it, fail the check"""
        pid, path = self.p.pid, self.log_path + ".stall.txt"

        def run(cmd, t=60):
            try:
                return subprocess.run(cmd, capture_output=True, text=True, timeout=t).stdout
            except Exception as x:
                return f"({' '.join(cmd[:2])}: {x})\n"
        parts = [f"STALL: {why}", f"engine pid {pid}", "", "last engine lines:", *self.recent[-40:], "",
                 run(["nvidia-smi"]), run(["ps", "-L", "-o", "tid,stat,pcpu,wchan:32,comm", "-p", str(pid)])]
        try:
            parts.append("engine log tail:\n" + "".join(open(self.log_path).readlines()[-40:]))
        except OSError:
            pass
        if shutil.which("gdb"):
            bt = ["gdb", "-batch", "-p", str(pid), "-ex", "thread apply all bt 25"]
            out = run(bt, 120)
            if "ptrace" in out or not out.strip():
                out = run(["sudo", "-n"] + bt, 120)
            parts.append("gdb backtrace:\n" + out)
        open(path, "w").write("\n".join(parts))
        vlog(f"!! {why}: diagnosis in {path}; stopping engine {pid}")
        self.p.kill()
        raise RuntimeError(f"stall: {why} (see {path})")

    def stat(self):
        self.send("JSTAT")
        return self.until(lambda l: l.startswith("JS "), what="JS")[-1]

    def job(self, line, wait=True, log=None):
        self.send(line)
        jid = line.split()[1]
        acc = self.until(lambda l: (l.startswith(("JACK ", "JERR ")) and l.split()[1] == jid), keep=log, what=f"JACK/JERR {jid}")
        if acc[-1].startswith("JERR") or not wait:
            return acc
        return acc + self.until(lambda l: l.split()[:1] in (["JDONE"], ["JERR"]) and l.split()[1] == jid, keep=log, what=f"JDONE {jid}")

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(60)
        except Exception:
            self.p.kill()


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))] if v else None


def gap_stats(g):
    return {"p50_ms": round(1e3 * pct(g, 50), 1), "p95_ms": round(1e3 * pct(g, 95), 1), "p99_ms": round(1e3 * pct(g, 99), 1),
            "max_ms": round(1e3 * max(g), 1)} if g else {}


def main():
    a = sys.argv[1:]
    exe, trunk, ple, out = a[:4]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    ctx = int(opt("--ctx", 98304))
    only = set(opt("--only", "parity,bggen,isolate,catchup,stop,memory").split(","))
    fault = opt("--fault")
    env = dict(os.environ, _LOG=out + (f".{fault}" if fault else "") + ".log")
    if fault:
        env["WM_BG_FAULT"] = fault
    src = tokens(f"{FX}/src/src-8k.tokens")
    mix = tokens(f"{FX}/mix-8k.tokens")
    big = tokens(f"{FX}/mix-32k.tokens")
    other = mix[:1500]                      # a prompt that moves the foreground somewhere else
    B = mix[2000:5000] + src[:1000]         # the "compacted" context a background job builds
    tail = src[1000:1200]                   # what the foreground added meanwhile
    C = src[2000:5000]                      # a summary request's prompt
    R = {"ctx": ctx, "env": {k: v for k, v in os.environ.items() if k.startswith("WM_")}, "fault": fault}
    e = Eng(exe, trunk, ple, ctx, env)
    R["info"] = e.info
    try:
        if fault:
            check("fault")
            ref = e.gen(B + tail, 48)
            e.gen(other, 8)
            jr = e.job("JOB f1 prefill " + ",".join(map(str, B)))
            got = e.gen(B + tail, 48)
            R["fault_test"] = {"job": jr[-1], "same_ids": got["ids"] == ref["ids"], "resume": got["resume"], "stat": e.stat()}
            return
        if "probe" in only:
            check("probe")
            ref = e.gen(B + tail, 64)
            P = {}
            e.gen(other, 8)
            for k in range(128, len(B), 128):                # the foreground reads B in 128-row requests
                e.gen(B[:k], 0, "prefill=1")
            P["fg_pieces_128"] = e.gen(B + tail, 64)
            e.gen(other, 8)
            e.gen(B, 0, "prefill=1")                         # the foreground holds what a background job would
            P["fg_split_like_bg"] = e.gen(B + tail, 64)
            e.gen(other, 8)
            P["fg_cold_again"] = e.gen(B + tail, 64)
            for name, key in (("bg_one_slice", "chunk=8192 "), ("bg_slices_128", "chunk=128 "), ("bg_slices_512", "chunk=512 ")):
                e.gen(other, 8)
                e.job(f"JOB {name} prefill {key}" + ",".join(map(str, B)))
                P[name] = e.gen(B + tail, 64)
            split = P["fg_split_like_bg"]["ids"]
            R["probe"] = {k: {"same_ids": v["ids"] == ref["ids"], "same_as_split": v["ids"] == split, "resume": v["resume"],
                              "first_diff": next((i for i, (x, y) in enumerate(zip(v["ids"], ref["ids"])) if x != y), None),
                              "tps": v["decode_tps"]} for k, v in P.items()}
            R["probe"]["ref_tps"] = ref["decode_tps"]
        if "memory" in only or "parity" in only:
            check("parity/memory")
            m0 = e.stat()
            cold = e.gen(B + tail, 64)                      # cold foreground
            e.gen(other, 8)
            e.gen(B, 0, "prefill=1")                        # the foreground holding what the job will build:
            ref = e.gen(B + tail, 64)                       # the reference (same split, so exact)
            e.gen(other, 8)                                 # the foreground moves on
            jl = []
            jr = e.job("JOB p1 prefill " + ",".join(map(str, B)), log=jl)
            m1 = e.stat()
            got = e.gen(B + tail, 64)                       # must adopt the background session
            m2 = e.stat()
            R["parity"] = {"same_ids": got["ids"] == ref["ids"], "same_as_cold": got["ids"] == cold["ids"],
                           "cold_vs_ref_first_diff": next((i for i, (x, y) in enumerate(zip(cold["ids"], ref["ids"])) if x != y), None),
                           "n": len(ref["ids"]), "resume": got["resume"],
                           "expect_resume": len(B) - 1, "ref_ttft_s": ref["ttft_s"], "adopt_ttft_s": got["ttft_s"],
                           "ref_tps": ref["decode_tps"], "adopt_tps": got["decode_tps"],
                           "job_ms": float(jr[-1].split()[4]) if jr[-1].startswith("JDONE") else jr[-1], "job_tokens": len(B), "jack": jr[0]}
            R["memory"] = {"before": m0, "with_session": m1, "after_adopt": m2}
        if "bggen" in only:
            check("bggen")
            e.gen(other, 8)
            jl = []
            e.job("JOB g1 gen 64 " + ",".join(map(str, C)), log=jl)
            bg_ids = [int(l.split()[2]) for _, l in jl if l.startswith("JT ")]
            e.gen(other[:700], 8)                           # off C, so the reference is cold
            ref = e.gen(C, 64)
            R["bggen"] = {"same_ids": bg_ids == ref["ids"], "n": len(bg_ids), "first_diff": next((i for i, (x, y) in enumerate(zip(bg_ids, ref["ids"])) if x != y), None)}
        if "isolate" in only:
            check("isolate")
            P = src[3000:7000]
            e.gen(other, 8)
            base = e.gen(P, 400)                            # alone
            e.gen(other, 8)
            for share in (0.25,):
                acc = e.job("JOB i1 prefill " + ",".join(map(str, big[:24000])), wait=False)
                if acc[-1].startswith("JERR"):              # refused at once (e.g. memory): nothing to measure
                    R["isolate"] = {"error": acc[-1], "same_ids": None, "stat": e.stat()}
                    break
                log = []
                busy = e.gen(P, 400, log=log)               # with a 24K background prompt read alongside
                jp = [l for l in busy["jlines"] if l.startswith("JP ")]
                # the job may end (or fail) during the foreground request: then its line is already in busy's lines
                end = [l for l in busy["jlines"] if l.startswith(("JDONE i1", "JERR i1"))]
                rest = end or e.until(lambda l: l.startswith(("JDONE i1", "JERR i1")), timeout=1200, what="JDONE i1")
                R["isolate"] = {"error": rest[-1] if rest[-1].startswith("JERR") else None,"same_ids": busy["ids"] == base["ids"], "n": len(base["ids"]),
                                "alone_tps": base["decode_tps"], "with_bg_tps": busy["decode_tps"],
                                "ratio": busy["decode_tps"] / base["decode_tps"] if base["decode_tps"] else None,
                                "alone_gaps": gap_stats(base["gaps"]), "with_bg_gaps": gap_stats(busy["gaps"]),
                                "bg_rows_during_fg": int(jp[-1].split()[2]) - int(jp[0].split()[2]) if len(jp) > 1 else 0,
                                "bg_done": rest[-1], "stat": e.stat()}
        if "catchup" in only:
            check("catchup")
            e.gen(other, 8)
            X = src[1200:1500]
            j1 = e.job("JOB c1 prefill " + ",".join(map(str, B)))
            j2 = e.job("JOB c2 prefill " + ",".join(map(str, B + X)))
            ref_ids = None
            got = e.gen(B + X + tail[:50], 32)
            R["catchup"] = {"first": j1[0], "second": j2[0], "reused": int(j2[0].split()[3]), "resume": got["resume"],
                            "expect_resume": len(B + X) - 1, "second_ms": float(j2[-1].split()[4]) if j2[-1].startswith("JDONE") else j2[-1]}
        if "stop" in only:
            check("stop")
            e.gen(other, 8)
            acc = e.job("JOB s1 prefill " + ",".join(map(str, big[:20000])), wait=False)
            if acc[-1].startswith("JERR"):
                d = acc
            else:
                time.sleep(2.0)
                e.send("JSTOP s1")
                d = e.until(lambda l: l.startswith(("JDONE s1", "JERR s1")), timeout=1200, what="JDONE s1 after JSTOP")
            g = e.gen(other + src[:100], 16)
            R["stop"] = {"done": d[-1], "fg_after_ok": len(g["ids"]) == 16, "stat": e.stat()}
    finally:
        R["stat_end"] = e.stat() if e.p.poll() is None else None
        e.close()
        json.dump(R, open(out + (f".{fault}" if fault else ""), "w"), indent=1)
        print(json.dumps(R, indent=1)[:6000])


if __name__ == "__main__":
    main()
