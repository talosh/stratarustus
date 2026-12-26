#!/usr/bin/env python3
"""UR5K-20: the thinking level is changed while a compaction runs. Drives one server on the engine mock (`mock_jobs_engine.py`).

  1. changed while the memory is written: what the background then reads must be the beginning of the next prompt (else the engine reads it all again)
  2. changed while the compacted conversation is read: that very request must be made from it, and the reading with the old level must be stopped

  seam_level_check.py --prod <folder with terminal/ and pack/tokenizer> --rust <strata-api> --work <empty folder> [--port 8098]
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
MEMORY = "## Objectives\nFinish the audit.\n## Facts\nLocker 1 holds 48 items; the key is on the desk.\n## Identifiers\n[m3] [m7]\n## Decisions\nUse the long form.\n## Pending\nNothing."


def talk(n):
    text = lambda who, i: f"{who} {i}: the survey of shelf {i % 7} found {i * 13 % 97} crates, tagged {who}-{i}, moved after check {i * 7 % 31}. " * 7
    m = [{"role": "system", "content": "You are an archive assistant."}]
    for i in range(n):
        m += [{"role": "user", "content": text("q", i)}, {"role": "assistant", "content": text("a", i)}]
    return m + [{"role": "user", "content": text("q", n)}]


def run(name, change_in):
    work = f"{a.work}/{name}"
    os.makedirs(work + "/seamless")
    json.dump([[ord("o"), ord("k"), 248046]], open(work + "/script.json", "w"))
    env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": T, "STRATA_SEAMLESS_DIR": work + "/seamless", "MOCK_RECORD": work + "/gens.log",
           "MOCK_SCRIPT": work + "/script.json", "MOCK_MEMORIES": json.dumps([tok.encode(MEMORY, parse_special=False)]), "MOCK_JOB_DELAY": "3",
           "STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": "2000", "STRATA_SEAMLESS_RETAIN": "600", "STRATA_SEAMLESS_MEMORY": "300",
           "STRATA_SEAMLESS_MIN_GAP_S": "1", "STRATA_SEAMLESS_IDLE_WAIT_S": "20"}
    p = subprocess.Popen([a.rust, f"127.0.0.1:{a.port}", "mock", "--", "python3", os.path.dirname(os.path.abspath(__file__)) + "/mock_jobs_engine.py", "--serve", "--max-ctx", "147456"],
                         env=env, stdout=open(work + "/server.log", "w"), stderr=subprocess.STDOUT)

    def call(path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", body and json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer test-only-key", "X-Strata-Seamless": "1"})
        with urllib.request.urlopen(r, timeout=60) as x:
            return x.headers.get("X-Strata-Seamless"), json.loads(x.read())
    ask = lambda n, level: call("/v1/chat/completions", {"messages": talk(n), "reasoning_effort": level, "max_tokens": 8})[0]

    def until(*states):
        for _ in range(400):
            if ((call("/v1/seamless")[1].get("job") or {}).get("state")) in states:
                return
            time.sleep(0.05)
        raise SystemExit(f"{name}: never in {states}")
    try:
        for _ in range(100):
            try:
                call("/health"); break
            except OSError:
                time.sleep(0.1)
        ask(12, "high")
        until(change_in)
        header = ask(13, "low")  # the change
        until(None)
        after = ask(14, "low")
    finally:
        p.terminate(); p.wait(10)
    L = open(work + "/gens.log").read().splitlines()
    ids = lambda l: l.split()[-1].split(",")
    gens = [ids(l) for l in L if l.startswith("GEN ") and " prefill=1 " not in l]
    read = [ids(l) for l in L if l.startswith("JOB ") and " prefill " in l]
    held = lambda prompt, given: next((i for i, (x, y) in enumerate(zip(prompt, given)) if x != y), min(len(prompt), len(given)))
    return {"header": header, "after": after, "prompts": [len(g) for g in gens], "read": [len(r) for r in read], "stopped": sum(l.startswith("JSTOP") for l in L),
            "next prompt begins with what was read": bool(read) and held(gens[-1], read[-1]) == len(read[-1]), "of the next prompt already read": max([held(gens[-1], x) for x in read + gens[:-1]])}


os.makedirs(a.work, exist_ok=False)
one, two = run("while-writing", "COMPACTING"), run("while-reading", "REBUILDING")
ok1 = one["next prompt begins with what was read"]
ok2 = (two["header"] or "").startswith("compacted") and two["stopped"] == 1 and two["prompts"][1] < two["prompts"][0] // 2 and two["of the next prompt already read"] > two["prompts"][1] * 9 // 10
for n, r, ok in (("changed while the memory is written", one, ok1), ("changed while the conversation is read", two, ok2)):
    print("ok  " if ok else "FAIL", n, json.dumps({k: (v[:28] if isinstance(v, str) else v) for k, v in r.items()}))
sys.exit(not (ok1 and ok2))
