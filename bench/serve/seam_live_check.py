#!/usr/bin/env python3
"""UR5K-26: the changes to a memory are asked for in the conversation itself. Drives one server on the engine mock (`mock_jobs_engine.py`).

  1. the second compaction (the first writes a memory): its job must begin with the very prompt that was sent last, end with the question and no thought, and ban
     thoughts and tool calls; the memory made of the answer stands in the next prompt
  2. the answer is no list of changes: the next job must be made from records, and its answer is used

  seam_live_check.py --prod <folder with terminal/ and pack/tokenizer> --rust <strata-api> --work <empty folder> [--port 8098]
"""
import argparse, json, os, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("prod", "rust", "work"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--port", type=int, default=8098)
a = ap.parse_args()
sys.path.insert(0, a.prod + "/terminal"); sys.path.insert(0, a.prod + "/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402
T = a.prod + "/pack/tokenizer"
V = json.load(open(T + "/vocab.json"))
tok = Tokenizer(sorted(V, key=V.get), open(T + "/merges.txt").read().splitlines(), json.load(open(T + "/token_type.json")), pre="qwen4")
enc = lambda t: tok.encode(t, parse_special=False)
MEMORY = """## Objectives
- Finish the audit of all seven shelves.
## Standing instructions
- Count twice.
## Facts and numbers
- Shelf 1 holds 13 crates at 10:00Z.
- Shelf 2 holds 26 crates at 10:05Z.
- Shelf 3 holds 39 crates at 10:10Z.
## Identifiers
- list /data/shelves.txt
## Decisions and lessons
- Use the long form.
- Moved crates are tagged.
## Pending actions and open questions
- Shelf 4 is next."""
CHANGES = "DROP 3\nSET 9: Shelf 5 is next, after check 12.\nADD Facts: Shelf 4 holds 52 crates at 11:00Z.\nADD Standing: Paint every shelf green."
WHOLE = "I am going on with the audit now. Let me look at the next shelf."


def talk(n):
    text = lambda who, i: f"{who} {i}: the survey of shelf {i % 7} found {i * 13 % 97} crates, tagged {who}-{i}, moved after check {i * 7 % 31}. " * 7
    m = [{"role": "system", "content": "You are an archive assistant."}]
    for i in range(n):
        m += [{"role": "user", "content": text("q", i)}, {"role": "assistant", "content": text("a", i)}]
    return m + [{"role": "user", "content": text("q", n)}]


def run(name, memories):
    work = f"{a.work}/{name}"
    os.makedirs(work + "/seamless")
    json.dump([[ord("o"), ord("k"), 248046]], open(work + "/script.json", "w"))
    env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": T, "STRATA_SEAMLESS_DIR": work + "/seamless", "MOCK_RECORD": work + "/gens.log",
           "MOCK_SCRIPT": work + "/script.json", "MOCK_MEMORIES": json.dumps([enc(m) for m in memories]), "STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": "4000",
           "STRATA_SEAMLESS_RETAIN": "600", "STRATA_SEAMLESS_MEMORY": "1000", "STRATA_SEAMLESS_MIN_GAP_S": "0", "STRATA_SEAMLESS_IDLE_WAIT_S": "20",
           "STRATA_SEAMLESS_EDIT": "1", "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_LIVE": "1"}
    p = subprocess.Popen([a.rust, f"127.0.0.1:{a.port}", "mock", "--", "python3", os.path.dirname(os.path.abspath(__file__)) + "/mock_jobs_engine.py", "--serve", "--max-ctx", "147456"],
                         env=env, stdout=open(work + "/server.log", "w"), stderr=subprocess.STDOUT)

    def call(path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", body and json.dumps(body).encode(),
                                   {"Content-Type": "application/json", "Authorization": "Bearer test-only-key", "X-Strata-Seamless": "1"})
        with urllib.request.urlopen(r, timeout=60) as x:
            return json.loads(x.read())

    def ask(n):
        call("/v1/chat/completions", {"messages": talk(n), "reasoning_effort": "high", "max_tokens": 8})
        for _ in range(400):
            if not (call("/v1/seamless").get("job") or {}).get("state"):
                return
            time.sleep(0.05)
        raise SystemExit(f"{name}: a job never ended")
    try:
        for _ in range(100):
            try:
                call("/health"); break
            except OSError:
                time.sleep(0.1)
        for n in range(16, 60, 2):
            ask(n)
            if sum(l.startswith("JOB ") and " gen " in l for l in open(work + "/gens.log")) >= len(memories):
                break
        ask(n + 1)
    finally:
        p.terminate(); p.wait(10)
    L = open(work + "/gens.log").read().splitlines()
    ids = lambda l: [int(x) for x in l.split()[-1].split(",")]
    return L, ids


os.makedirs(a.work, exist_ok=False)
ok = []


def check(what, good, more=""):
    ok.append(good); print("ok  " if good else "FAIL", what, more)


L, ids = run("live", [MEMORY, CHANGES])
jobs = [i for i, l in enumerate(L) if l.startswith("JOB ") and " gen " in l]
job, before = L[jobs[1]], [l for l in L[:jobs[1]] if l.startswith("GEN ")][-1]
text = tok.decode(ids(job)[-900:])
same = next((i for i, (x, y) in enumerate(zip(ids(before), ids(job))) if x != y), len(ids(before)))
check("the job begins with the prompt sent last", same >= len(ids(before)) - 6, f"{same} of {len(ids(before))} tokens, {len(ids(job)) - same} behind them")
check("it ends with the question and no thought", text.rstrip().endswith("<think></think>") and "Write the changes now." in text, repr(text[-70:]))
check("thoughts and tool calls are banned", job.split("logit_bias=")[-1].split()[0].count(":-100") == 2)
last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
check("the next prompt has the changed memory", "Shelf 4 holds 52 crates" in last and "Shelf 5 is next" in last and "Shelf 1 holds" not in last and "Shelf 3 holds" in last)
at = last.find("Paint every shelf green")
check("what the user never said is a decision", last.rfind("## ", 0, at) == last.find("## Decisions"), last[last.rfind("## ", 0, at):][:24])

L, ids = run("no-changes", [MEMORY, WHOLE, CHANGES])
jobs = [l for l in L if l.startswith("JOB ") and " gen " in l]
check("an answer that is no list: the next job is made from records", len(jobs) == 3 and "logit_bias" in jobs[1] and "logit_bias" not in jobs[2] and "<history>" in tok.decode(ids(jobs[2])))
last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
check("and its answer is used", "Shelf 4 holds 52 crates" in last)
sys.exit(not all(ok))
