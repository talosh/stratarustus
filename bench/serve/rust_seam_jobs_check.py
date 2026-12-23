#!/usr/bin/env python3
"""G4: does the Rust server run seamless compaction jobs the way the Python server (T069 seamless.py) does?

Both servers drive the same engine mock (`mock_jobs_engine.py`, which speaks the JOB / JSTOP / JSHARE lines) and get the same conversations in
the same order, one request at a time, waiting for the background job between steps. Compared after every step:
  - every line each server wrote to the engine (GEN and JOB lines, token ids included),
  - the response headers (`X-Strata-Seamless`) and, for streams, the wait comments,
  - records.json (key, k, strip_to, replacement, memory/shadow token counts) and the journal (kind, state, counts, reasons; not times),
  - /v1/seamless (keys and counts).
Phases (each on fresh servers):
  chain    two compactions in a row (the second one carries the first memory), then a `strata_base` request against the first
  rewrite  a memory that points back to the one it replaces is written again; a memory without its sections fails the job
  prewarm  STRATA_SEAMLESS_PREWARM=1 (the P5000 line's setting): older thoughts are left out of every request, and after each complete reply the
           engine reads the next prompt's beginning (a GEN with prefill=1: compared with its option and its ids)
  long     a memory longer than its limit is continued (twice), so that its last sections are there; UP5K-5
  wait     a request that meets its conversation's running job waits for the memory (JSON and stream), jobs that take seconds
Needs no GPU. `--prod` is a copy of production's terminal/ with seamless.py, seamless_memory.md and server-seamless-base.patch applied.
"""
import argparse, json, os, subprocess, sys, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--prod", required=True, help="the Python side: a directory with terminal/ (patched), pack/ and venv/")
ap.add_argument("--rust", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--phases", default="chain,rewrite,long,prewarm,wait")
ap.add_argument("--py-port", type=int, default=8099)
ap.add_argument("--rs-port", type=int, default=8098)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = HERE + "/mock_jobs_engine.py"

sys.path.insert(0, a.prod + "/terminal"); sys.path.insert(0, a.prod + "/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402
tdir = a.prod + "/pack/tokenizer"
vocab = json.load(open(tdir + "/vocab.json"))
tok = Tokenizer(sorted(vocab, key=vocab.get), open(tdir + "/merges.txt").read().splitlines(), json.load(open(tdir + "/token_type.json")), pre="qwen4")
enc = lambda t: tok.encode(t, parse_special=False)

MEMORY = "## Objectives\nFinish the {n} audit.\n## Facts\nLocker 1 holds 48 items; the key is on the desk.\n## Identifiers\n[m3] [m7]\n## Decisions\nUse the long form.\n## Pending\nNothing."
KNOBS = {"STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": "2000", "STRATA_SEAMLESS_RETAIN": "600", "STRATA_SEAMLESS_MEMORY": "300",
         "STRATA_SEAMLESS_MIN_GAP_S": "1", "STRATA_SEAMLESS_IDLE_WAIT_S": "20", "STRATA_SEAMLESS_KEEP_THOUGHTS": "2"}


def para(tag, i, words=110):
    base = f"{tag} {i}: the survey of shelf {i % 7} found {i * 13 % 97} crates, tagged {tag}-{i}, moved after check {i * 7 % 31}. "
    return (base * (words // 18 + 1))[: words * 6]


def conversation(tag, exchanges, extra_user=None):
    m = [{"role": "system", "content": "You are an archive assistant."}]
    for i in range(exchanges):
        m.append({"role": "user", "content": para(tag + "-q", i)})
        # every other reply carries a thought, so the keep-thoughts rule has something to cut
        a_ = {"role": "assistant", "content": para(tag + "-a", i)}
        if i % 2 == 0:
            a_["reasoning_content"] = para(tag + "-t", i, 40)
        m.append(a_)
    m.append({"role": "user", "content": extra_user or para(tag + "-last", exchanges)})
    return m


class Arm:
    def __init__(self, name, port, work, env):
        self.name, self.port, self.dir, self.env = name, port, work, env
        self.seen = 0

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def get(self, path):
        r = urllib.request.Request(self.url(path), headers={"Authorization": "Bearer test-only-key"})
        return json.loads(urllib.request.urlopen(r, timeout=30).read())

    def post(self, body, stream=False):
        body = dict(body, stream=stream, max_tokens=8)
        r = urllib.request.Request(self.url("/v1/chat/completions"), json.dumps(body).encode(),
                                   {"Content-Type": "application/json", "Authorization": "Bearer test-only-key", "X-Strata-Seamless": "1"})
        try:
            resp = urllib.request.urlopen(r, timeout=120)
            data = resp.read().decode()
            return resp.status, resp.headers.get("X-Strata-Seamless"), data
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("X-Strata-Seamless"), e.read().decode()

    def lines(self):
        """the lines written to the engine since the last call"""
        path = self.dir + "/gens.log"
        all_ = open(path).read().splitlines() if os.path.exists(path) else []
        new, self.seen = all_[self.seen:], len(all_)
        # a GEN line's options are spelled by each server in its own way (the engine takes both; the real-engine gate compares the answers):
        # compare the output limit and the prompt ids
        return [" ".join([l.split()[0], l.split()[1], *(["prefill=1"] if " prefill=1 " in l else []), l.split()[-1]]) if l.startswith("GEN ") else l for l in new]

    def idle(self, timeout=60):
        """until the conversation's job is over"""
        t0 = time.time()
        time.sleep(0.5)
        while time.time() - t0 < timeout:
            s = self.get("/v1/seamless")
            if s.get("job") is None:
                time.sleep(0.6)  # the engine's last lines
                return s
            time.sleep(0.3)
        raise SystemExit(f"{self.name}: the job did not end in {timeout} s")

    def records(self):
        p = self.dir + "/seamless/records.json"
        if not os.path.exists(p):
            return []
        rs = json.load(open(p))
        return sorted([{"key": r["key"], "k": r["k"], "strip_to": r.get("strip_to", 0), "replacement": r["replacement"], "n": r.get("n"),
                        "memory_tokens": r.get("memory_tokens"), "shadow_tokens": r.get("shadow_tokens")} for r in rs], key=lambda r: (r["k"], r["key"]))

    def journal(self):
        p = self.dir + "/seamless/journal.jsonl"
        if not os.path.exists(p):
            return []
        out = []
        for l in open(p):
            e = json.loads(l)
            for k in ("t", "s"):
                e.pop(k, None)
            out.append(e)
        return out

    def stop(self):
        pass


class PyArm(Arm):
    def start(self):
        env = {**os.environ, **self.env, "STRATA_PROD": a.prod, "MOCK_ENGINE": MOCK}
        subprocess.run([HERE + "/mock_server.sh", "start", self.dir, str(self.port)], env=env, check=True, capture_output=True)

    def stop(self):
        subprocess.run([HERE + "/mock_server.sh", "stop", self.dir], env={**os.environ, "STRATA_PROD": a.prod}, capture_output=True)


class RsArm(Arm):
    def start(self):
        os.makedirs(self.dir + "/seamless", exist_ok=True)
        open(self.dir + "/gens.log", "w").close()
        env = {**os.environ, **self.env, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": tdir, "STRATA_SEAMLESS_DIR": self.dir + "/seamless",
               "MOCK_RECORD": self.dir + "/gens.log"}
        self.log = open(self.dir + "/server.log", "w")
        self.proc = subprocess.Popen([a.rust, f"127.0.0.1:{self.port}", "mock", "--", "python3", MOCK, "--serve", "--max-ctx", "147456"], env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(60):
            try:
                self.get("/health")
                return
            except Exception:
                time.sleep(0.5)
        raise SystemExit("the Rust server did not come up; see " + self.dir + "/server.log")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except Exception:
            self.proc.kill()


def sse(data):
    comments, text, finish = [], "", None
    for ev in data.split("\n\n"):
        ev = ev.strip()
        if ev.startswith(": strata-seamless"):
            comments.append(ev)
        elif ev.startswith("data: ") and ev != "data: [DONE]":
            try:
                c = json.loads(ev[6:])["choices"]
            except Exception:
                continue
            if c:
                text += c[0]["delta"].get("content") or ""
                finish = c[0].get("finish_reason") or finish
    return {"comments": comments, "text": text, "finish": finish}


results, bad = [], 0


def compare(phase, step, py, rs, what):
    global bad
    ok = py == rs
    if not ok:
        bad += 1
    results.append({"phase": phase, "step": step, "what": what, "equal": ok, **({} if ok else {"python": py, "rust": rs})})
    print(f"  {'=' if ok else '!'} {step}: {what}" + ("" if ok else "  DIFFERENT"))
    if not ok:
        for name, v in (("python", py), ("rust", rs)):
            t = json.dumps(v, ensure_ascii=False)
            print(f"      {name}: {t[:600]}")


def run_phase(name, env, script):
    work = f"{a.work}/{name}"
    subprocess.run(["rm", "-rf", work])
    os.makedirs(work + "/py", exist_ok=True)
    os.makedirs(work + "/rs", exist_ok=True)
    json.dump([[ord("o"), ord("k"), 248046]], open(work + "/script.json", "w"))
    env = {**env, "MOCK_SCRIPT": work + "/script.json"}
    arms = [PyArm("python", a.py_port, work + "/py", env), RsArm("rust", a.rs_port, work + "/rs", env)]
    for x in arms:
        x.start()
    print(f"[{name}]")
    try:
        script(name, *arms)
    finally:
        for x in arms:
            x.stop()


def step(phase, label, py, rs, body, stream=False, idle=True):
    """the same request to both arms; compare engine lines, headers, the wait comments, and what the job left behind"""
    out = {}
    for x in (py, rs):
        code, hdr, data = x.post(body, stream)
        out[x.name] = (code, hdr, sse(data) if stream and code == 200 else data)
        if idle:
            x.idle()
    compare(phase, label, out["python"][0], out["rust"][0], "status")
    compare(phase, label, out["python"][1], out["rust"][1], "X-Strata-Seamless")
    if stream and out["python"][0] == 200:
        compare(phase, label, out["python"][2], out["rust"][2], "stream (wait comments, text, finish)")
    compare(phase, label, py.lines(), rs.lines(), "lines sent to the engine")
    compare(phase, label, py.records(), rs.records(), "records.json")
    compare(phase, label, py.journal(), rs.journal(), "journal")
    return out


def base_of(header):
    f = dict(p.split("=", 1) for p in (header or "").split("; ") if "=" in p)
    return f.get("base"), int(f["replaced"]) if "replaced" in f else None


def chain(name, py, rs):
    c12 = conversation("alpha", 12)
    step(name, "request 1 (long: a job is planned)", py, rs, {"messages": c12, "reasoning_effort": "off"})
    c13 = conversation("alpha", 12, extra_user=None) + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("alpha-next", 1)}]
    out = step(name, "request 2 (the compaction applies)", py, rs, {"messages": c13, "reasoning_effort": "off"})
    hdr = out["python"][1]
    compare(name, "request 2", bool(hdr and hdr.startswith("compacted")), True, "the header says compacted")
    # the strata_base protocol: only the messages after the first k
    key, k = base_of(hdr)
    if key and k:
        step(name, "request 3 (strata_base: the tail only)", py, rs, {"messages": c13[k:], "strata_base": {"key": key, "k": k}, "reasoning_effort": "off"})
    c26 = conversation("alpha", 26)
    step(name, "request 4 (longer: the second job carries the first memory)", py, rs, {"messages": c26, "reasoning_effort": "off"})
    step(name, "request 5 (second compaction applies)", py, rs, {"messages": c26 + [{"role": "assistant", "content": "fine"}, {"role": "user", "content": para("alpha-more", 2)}],
                                                               "reasoning_effort": "off"})
    sp, sr = py.get("/v1/seamless"), rs.get("/v1/seamless")
    for s_ in (sp, sr):
        s_["job"] = None if s_["job"] is None else "running"
    compare(name, "status", sp, sr, "/v1/seamless")


def rewrite(name, py, rs):
    c12 = conversation("beta", 12)
    step(name, "request 1 (memory without its sections: the job fails)", py, rs, {"messages": c12, "reasoning_effort": "off"})
    time.sleep(1.5)  # MIN_GAP_S
    step(name, "request 2 (planned again, a good memory)", py, rs, {"messages": c12 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("beta-2", 1)}], "reasoning_effort": "off"})
    c26 = conversation("beta", 26)
    time.sleep(1.5)
    step(name, "request 3 (second memory points back: written again)", py, rs, {"messages": c26, "reasoning_effort": "off"})
    step(name, "request 4 (applies)", py, rs, {"messages": c26 + [{"role": "assistant", "content": "k"}, {"role": "user", "content": para("beta-3", 1)}], "reasoning_effort": "off"})


def prewarm(name, py, rs):
    c4 = conversation("eta", 4)  # short: no job, the thoughts are trimmed and the next prompt is read
    out = step(name, "request 1 (a short chat: read ahead after the reply)", py, rs, {"messages": c4})
    ahead = [l for l in open(rs.dir + "/gens.log").read().splitlines() if " prefill=1 " in l]
    compare(name, "request 1", len(ahead), 1, "one read-ahead was sent")
    c5 = c4 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("eta-next", 1)}]
    step(name, "request 2 (follows it, stream)", py, rs, {"messages": c5}, stream=True)
    tools = [{"type": "function", "function": {"name": "look", "description": "Look at a shelf.", "parameters": {"type": "object", "properties": {"shelf": {"type": "integer"}}}}}]
    call = {"role": "assistant", "content": "", "reasoning_content": para("eta-t", 9, 30), "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{\"shelf\": 3}"}}]}
    step(name, "request 3 (a tool loop)", py, rs, {"messages": c5 + [call, {"role": "tool", "tool_call_id": "call_1", "content": para("eta-r", 3)}], "tools": tools})
    c12 = conversation("theta", 12)
    step(name, "request 4 (long: a job is planned)", py, rs, {"messages": c12, "reasoning_effort": "off"})
    step(name, "request 5 (the compaction applies)", py, rs, {"messages": c12 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("theta-next", 1)}], "reasoning_effort": "off"})


def wait(name, py, rs):
    # HOLD is small here: a long prompt plans its job and then waits for it (the jobs take seconds in this mock), JSON and stream
    t = {}
    for x in (py, rs):
        t0 = time.time()
        step_one = x.post({"messages": conversation("gamma", 12), "reasoning_effort": "off"})
        t[x.name] = round(time.time() - t0, 1)
        x.idle()
        x.first = step_one
    print(f"    waited (JSON): python {t['python']} s, rust {t['rust']} s")
    compare(name, "waiting request (JSON)", [py.first[0], py.first[1]], [rs.first[0], rs.first[1]], "status and header")
    compare(name, "waiting request (JSON)", t["python"] > 1.5 and t["rust"] > 1.5, True, "both waited for the job")
    compare(name, "waiting request (JSON)", py.lines(), rs.lines(), "lines sent to the engine")
    compare(name, "waiting request (JSON)", py.records(), rs.records(), "records.json")
    compare(name, "waiting request (JSON)", py.journal(), rs.journal(), "journal")
    out = step(name, "waiting request (stream)", py, rs, {"messages": conversation("delta", 12), "reasoning_effort": "off"}, stream=True)
    compare(name, "waiting request (stream)", out["python"][2]["comments"][:1], [": strata-seamless waiting 0"], "the first wait comment (Python)")
    compare(name, "waiting request (stream)", out["python"][1], "on; job=waiting", "the early header (Python)")
    # the next request of the same conversation reads the compaction at once
    d13 = conversation("delta", 12) + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("delta-2", 1)}]
    step(name, "request after the wait (stream)", py, rs, {"messages": d13, "reasoning_effort": "off"}, stream=True)


def long(name, py, rs):
    c12 = conversation("iota", 12)
    step(name, "request 1 (the memory meets its limit twice and goes on)", py, rs, {"messages": c12, "reasoning_effort": "off"})
    jobs = [l.split()[1] for l in open(rs.dir + "/gens.log").read().splitlines() if l.startswith("JOB ") and " gen " in l]
    compare(name, "request 1", [j[-2:] for j in jobs], ["1s", "c1", "c2"], "the memory and its two continuations")
    text = json.dumps(rs.records())
    compare(name, "request 1", ["## Pending" in text, "## Tool calls" in text, "the very end" in text], [True, True, True], "the last sections are in the record")
    step(name, "request 2 (applies)", py, rs, {"messages": c12 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": para("iota-2", 1)}], "reasoning_effort": "off"})


def main():
    phases = a.phases.split(",")
    mem = [enc(MEMORY.format(n="first")), enc(MEMORY.format(n="second"))]
    if "chain" in phases:
        run_phase("chain", {**KNOBS, "MOCK_MEMORIES": json.dumps(mem)}, chain)
    if "rewrite" in phases:
        points = MEMORY.format(n="second") + "\nThe rest is as recorded previously."
        mems = [enc(MEMORY.format(n="first")), enc(points), enc(MEMORY.format(n="third"))]
        run_phase("rewrite", {**KNOBS, "MOCK_MEMORIES": json.dumps(mems), "MOCK_MEMORY_BAD": "1"}, rewrite)
    if "long" in phases:
        filler = "".join(f"- shelf {i} holds {i * 13 % 97} crates [m{i}]\n" for i in range(200))
        ids = enc(MEMORY.format(n="first").split("## Pending")[0] + filler)[:640] + enc("\n## Pending\n- count shelf 9\n## Tool calls\n- the very end")
        assert 600 < len(ids) <= 750, len(ids)              # limit 450, then twice 150
        run_phase("long", {**KNOBS, "MOCK_MEMORIES": json.dumps([ids])}, long)
    if "prewarm" in phases:
        run_phase("prewarm", {**KNOBS, "MOCK_MEMORIES": json.dumps(mem), "STRATA_SEAMLESS_PREWARM": "1"}, prewarm)
    if "wait" in phases:
        run_phase("wait", {**KNOBS, "MOCK_MEMORIES": json.dumps(mem), "MOCK_JOB_DELAY": "2", "STRATA_SEAMLESS_HOLD": "0.02"}, wait)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"compared": len(results), "different": bad, "results": results}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(results)} comparisons, {bad} different")
    sys.exit(1 if bad else 0)


main()
