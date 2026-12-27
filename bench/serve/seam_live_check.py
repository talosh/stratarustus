#!/usr/bin/env python3
"""UR5K-26, 28, 29, 31, 33, 36, 37: the changes to a memory are asked for in the conversation itself. Drives one server on the engine mock (`mock_jobs_engine.py`).

  1. the second compaction (the first writes a memory): its job must begin with the very prompt that was sent last, end with the question and no thought, and ban
     thoughts and tool calls; the memory made of the answer stands in the next prompt
  2. the answer is no list of changes: the next job must be made from records, and its answer is used
  3. the answer thinks aloud, writes entries back as they were, or counts on past the last entry: the job is stopped, and the next one goes on from what was good, behind the newest prompt
  4. the answer drops an entry and writes nothing: asked once more. It meets its length limit: it goes on where it stopped, and its last entry is in the memory;
     when it cannot go on, what there was is used
  5. asked from records (without LIVE), a memory over its limit: the answer drops all entries and writes them again. The job is stopped, and the next one is asked about
     a memory within the limit; messages the client wrote by itself are marked as notices, and a new standing instruction out of one is a decision,
     also when the memory is written whole after two answers that cannot be used
  6. a request longer than URGENT meets a job that reads the new conversation: with FINISH the job goes on, without it the next request switches over

  seam_live_check.py --prod <folder with terminal/ and pack/tokenizer> --rust <strata-api> --work <empty folder> [--port 8098]
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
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


EVENT = ""


def talk(n):
    text = lambda who, i: (EVENT if who == "q" and i % 2 else "") + f"{who} {i}: the survey of shelf {i % 7} found {i * 13 % 97} crates, tagged {who}-{i}, moved after check {i * 7 % 31}. " * 7
    m = [{"role": "system", "content": "You are an archive assistant."}]
    for i in range(n):
        m += [{"role": "user", "content": text("q", i)}, {"role": "assistant", "content": text("a", i)}]
    return m + [{"role": "user", "content": text("q", n)}]


def run(name, memories, meet=False, **more):
    work = f"{a.work}/{name}"
    os.makedirs(work + "/seamless")
    json.dump([[ord("o"), ord("k"), 248046]], open(work + "/script.json", "w"))
    env = {**os.environ, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": T, "STRATA_SEAMLESS_DIR": work + "/seamless", "MOCK_RECORD": work + "/gens.log",
           "MOCK_SCRIPT": work + "/script.json", "MOCK_MEMORIES": json.dumps([enc(m) for m in memories]), "STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": "4000",
           "STRATA_SEAMLESS_RETAIN": "600", "STRATA_SEAMLESS_MEMORY": "1000", "STRATA_SEAMLESS_MIN_GAP_S": "0", "STRATA_SEAMLESS_IDLE_WAIT_S": "20",
           "STRATA_SEAMLESS_EDIT": "1", "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_LIVE": "1", **more}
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
            state = (call("/v1/seamless").get("job") or {}).get("state")
            if not state or meet and state == "REBUILDING":
                return state
            time.sleep(0.05)
        raise SystemExit(f"{name}: a job never ended")
    try:
        for _ in range(100):
            try:
                call("/health"); break
            except OSError:
                time.sleep(0.1)
        for n in range(16, 60, 2):
            if ask(n):
                call("/v1/chat/completions", {"messages": talk(n + 1), "reasoning_effort": "high", "max_tokens": 8})
                time.sleep(3)
                return open(work + "/server.log").read(), None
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
check("it ends with the question and no thought", text.endswith("<think></think>Changes to the memory:\n") and "Write the changes now." in text, repr(text[-70:]))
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

ALOUD = "I need to go through the messages one by one and see which entries they change, and then think about what to write for each of them. " * 8
SAME = "DROP 3\nSET 4: Shelf 2 holds 26 crates at 10:05Z.\nDROP 5\nSET 5: Shelf 3 holds 39 crates at 10:10Z.\nSET 6: list /data/shelves.txt\nSET 7: Use the long form.\n" + "SET 8: Moved crates are tagged.\n" * 9
PAST = "".join(f"DROP {i}\n" for i in range(3, 400))
STUCK = "DROP 3\nSET 9: Shelves by hour: " + "0, " * 600
for name, first, kept, then in (("past", PAST, "", " Facts: Shelf 4 holds 52 crates at 11:00Z.\nDROP 3\nSET 9: Shelf 5 is next, after check 12."),
                                ("aloud", ALOUD, "", " Facts: Shelf 4 holds 52 crates at 11:00Z.\nDROP 3\nSET 9: Shelf 5 is next, after check 12."),
                                ("same", SAME, "DROP 3\n", " Facts: Shelf 4 holds 52 crates at 11:00Z.\nSET 9: Shelf 5 is next, after check 12."),
                                ("stuck", STUCK, "DROP 3\n", " Facts: Shelf 4 holds 52 crates at 11:00Z.\nSET 9: Shelf 5 is next, after check 12.")):
    L, ids = run(name, [MEMORY, first, then], MOCK_TOKEN_S="0.01")
    jobs = [i for i, l in enumerate(L) if l.startswith("JOB ") and " gen " in l]
    job, before = L[jobs[2]], [l for l in L[:jobs[2]] if l.startswith("GEN ")][-1]
    same = next((i for i, (x, y) in enumerate(zip(ids(before), ids(job))) if x != y), len(ids(before)))
    stopped = [l.split()[1] for l in L[jobs[1]:jobs[2]] if l.startswith("JSTOP ")]
    check(f"{name}: the job is stopped, the next one goes on from what was good", stopped == [L[jobs[1]].split()[1]] and tok.decode(ids(job)[-60:]).endswith("Changes to the memory:\n" + kept + "ADD"), repr(tok.decode(ids(job)[-12:])))
    check(f"{name}: in the conversation, behind its newest prompt", "logit_bias" in job and same >= len(ids(before)) - 6, f"{len(ids(job)) - same} tokens to read")
    last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
    check(f"{name}: both parts are in the memory", "Shelf 4 holds 52 crates" in last and "Shelf 5 is next" in last and "Shelf 1 holds" not in last and "Shelf 2 holds" in last and "go through the messages" not in last and "by hour" not in last)

L, ids = run("nothing", [MEMORY, "DROP 3", CHANGES])
jobs = [l for l in L if l.startswith("JOB ") and " gen " in l]
last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
check("an update that writes nothing is asked for once more", len(jobs) == 3 and "<history>" in tok.decode(ids(jobs[2])) and "Shelf 4 holds 52 crates" in last)

MANY = "DROP 3\n" + "".join(f"ADD Facts: Shelf {i} holds {i * 13} crates at 11:{i}Z.\n" for i in range(10, 48)) + "ADD Decisions: Count the blue crates first."
for bad in "01":
    L, ids = run("cut" + bad, [MEMORY, MANY], MOCK_EXTEND_BAD=bad)
    jobs = [l for l in L if l.startswith("JOB ") and " gen " in l]
    last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
    if bad == "0":
        a1, a2 = ids(jobs[1]), ids(jobs[2])
        check("a cut-off update goes on where it stopped", jobs[2].split()[1] == jobs[1].split()[1] + "c1" and a2[:len(a1)] == a1 and "logit_bias" in jobs[2], f"{len(a1)} -> {len(a2)} tokens, {len(jobs) - 2} times")
        check("and nothing of it is missing", all(f"Shelf {i} holds {i * 13} crates" in last for i in range(10, 48)) and "Count the blue crates first" in last and "Shelf 1 holds" not in last)
    else:
        check("when it cannot go on, what there was is used", len(jobs) == 3 and "Shelf 20 holds 260 crates" in last and "Count the blue crates first" not in last and "Shelf 2 holds" in last)

EVENT = "[Sat 2026-12-26 23:01 UTC] [Event \u00b7 shelves]\n"
SHELVES = [f"- Shelf {i} holds {i * 13} crates at 10:{i:02d}Z, counted twice by two people, with the long form and a tag on every crate that was moved since the last count." for i in range(10, 40)]
BIG = MEMORY.replace("- Shelf 1 holds", "\n".join(SHELVES) + "\n- Shelf 1 holds")
OLD = [l[2:] for l in BIG.split("\n") if l.startswith("- ")]
COPY = "".join(f"DROP {i}\n" for i in range(1, len(OLD) + 1)) + "".join(f"ADD Facts: {t}\n" for t in OLD)
THEN = " Facts: Shelf 44 holds 572 crates at 11:00Z.\nADD Facts: Shelf 45 holds 585 crates at 11:01Z.\nADD Decisions: Count the blue crates first.\nADD Standing: Paint every shelf green [m%d].\nADD Standing: Close door 7 at night [m%d]."
L, ids = run("copy", [BIG, COPY, THEN % (4, 2)], MOCK_TOKEN_S="0.004", STRATA_SEAMLESS_LIVE="0", STRATA_SEAMLESS_NOTICES="[Event,[Scheduled message")
jobs = [i for i, l in enumerate(L) if l.startswith("JOB ") and " gen " in l]
one, two = tok.decode(ids(L[jobs[1]])), tok.decode(ids(L[jobs[2]]))
stopped = [l.split()[1] for l in L[jobs[1]:jobs[2]] if l.startswith("JSTOP ")]
check("copy: the job is stopped, the next one begins with something new", len(jobs) == 3 and stopped == [L[jobs[1]].split()[1]] and two.endswith("Changes to the memory:\nADD"), repr(two[-28:]))
size = lambda t: t[t.index("Size: the memory has"):].split("\n")[0]
check("copy: it is asked about a memory within its limit", "too long" in size(one) and "There is room for" in size(two) and one.count("] Shelf ") > two.count("] Shelf ") >= 8, size(one)[21:62] + " -> " + size(two)[21:62])
who = lambda t: {m[1]: m[2] for m in re.finditer(r"(?m)^\[m(\d+)\] (\w+): ", t)}
check("copy: what the client wrote is a notice", who(two).get("2") == "notice" and who(two).get("4") == "user" and "assistant" in who(two).values(), str(list(who(two).items())[:5]))
last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
part = lambda t: last[:last.find(t)].rsplit("## ", 1)[-1].split("\n")[0] if t in last else None
check("copy: the update is in the memory, a notice is no standing instruction", part("Shelf 45 holds 585") == "Facts and numbers" and part("Paint every shelf green") == "Standing instructions" and part("Close door 7") == "Decisions and lessons",
      str([part(t) for t in ("Shelf 45 holds 585", "Paint every shelf green", "Close door 7")]))

# two answers that cannot be used: the memory is written whole, and what it adds to the standing instructions is held to the same rule (UR5K-36)
head = re.search(r"(?m)^## Standing.*$", MEMORY)[0]
WHOLE = MEMORY.replace(head, head + "\n- Paint every shelf green [m4]\n- Close door 7 at night [m2]")
L, ids = run("whole", [MEMORY, "I cannot say.", "Nothing comes to mind.", WHOLE], STRATA_SEAMLESS_LIVE="0", STRATA_SEAMLESS_NOTICES="[Event,[Scheduled message")
last = tok.decode(ids([l for l in L if l.startswith("GEN ")][-1]))
check("whole: a notice is no standing instruction there either", part("Paint every shelf green") == "Standing instructions" and part("Close door 7") == "Decisions and lessons",
      str([part(t) for t in ("Paint every shelf green", "Close door 7")]) + f" after {sum(l.startswith('JOB ') and ' gen ' in l for l in L)} jobs")
EVENT = ""

for finish in "10":
    log, _ = run("finish" + finish, [MEMORY], meet=True, MOCK_JOB_DELAY="1.5", STRATA_SEAMLESS_URGENT="4100", STRATA_SEAMLESS_FINISH=finish, STRATA_SEAMLESS_PACE="1", STRATA_SEAMLESS_PACE_PHASES="1")
    urgent, whole = " urgent at " in log, "DONE in" in log and "the next request reads what the background has not" not in log
    check("a long request meets the reading: " + ("it goes on to its end" if finish == "1" else "the next request switches over (without FINISH)"), (not urgent and whole) if finish == "1" else (urgent and not whole))
sys.exit(not all(ok))
