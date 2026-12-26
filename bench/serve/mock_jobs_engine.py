#!/usr/bin/env python3
"""A mock of the strata-wm `--serve` engine that also speaks the background-job lines of seamless compaction (JOB / JSTOP / JSTAT / JSHARE).

Upstream's `q4s_mock_engine.py` only knows GEN. This one is for comparing two servers (the Python one and the Rust one) that drive the same
engine: every line it receives is appended to $MOCK_RECORD (the GEN lines and the JOB lines, token ids included), so what each server sent can
be compared byte for byte. It does no model work:

  GEN <max_new> [key=value ...] <ids>      T lines from the next script entry (a list of token ids; $MOCK_SCRIPT is a JSON list of lists,
                                            one per GEN in turn, the last one repeats), RESUME for a common prefix, PP, STAT, DONE
  STOP                                     ends the running GEN (DONE ... cancel)
  JOB <id> prefill [chunk=N] <ids>         JACK, a few JP lines, JDONE <id> 0 <held> <ms> stop
  JOB <id> gen <max_new> [keys] <ids>      JACK, JT lines of the memory ($MOCK_MEMORY_IDS: a JSON list of token ids, or $MOCK_MEMORIES: a list
                                            of them, one per memory job in turn; $MOCK_MEMORY_BAD: that
                                            many first jobs get the text of $MOCK_MEMORY_BAD_IDS instead), JDONE <id> <n> <held> <ms> stop
                                            A memory longer than <max_new> ends with "length"; a job whose id ends in c<n>
                                            goes on with the rest of it
  JSTOP <id>                               the job ends with JDONE ... cancel
  JSTAT                                    JS running=<n>
  JSHARE <x>                               remembered (and recorded)

The jobs finish at once: the point is the lines, not the timing. $MOCK_JOB_DELAY (seconds) delays JDONE, to let a request meet a job that runs;
$MOCK_TOKEN_S (seconds) passes between two JT lines, to let the server stop a job while it writes. $MOCK_EXTEND_BAD=1: a job that goes on (c<n>) fails.
"""
import json
import os
import re
import sys
import threading
import time

END = (248046, 248044)


def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def env_ids(name, default):
    raw = os.environ.get(name)
    return json.loads(raw) if raw else default


def env_get(name):
    """$MOCK_<name>, or $Q4S_MOCK_<name> (what mock_server.sh sets for upstream's mock)"""
    return os.environ.get("MOCK_" + name) or os.environ.get("Q4S_MOCK_" + name)


def main():
    args = sys.argv[1:]
    if "--serve" not in args:
        say("ERR this mock only serves")
        return 2
    opts = {}
    i = 0
    while i < len(args):
        if args[i].startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            opts[args[i]] = args[i + 1]
            i += 2
        else:
            opts[args[i]] = True
            i += 1
    ctx = int(opts.get("--max-ctx", opts.get("--max-context", 147456)))
    record = open(env_get("RECORD"), "a", encoding="utf-8") if env_get("RECORD") else None
    scripts = []
    if env_get("SCRIPT"):
        data = json.loads(open(env_get("SCRIPT"), encoding="utf-8").read())
        scripts = data if data and isinstance(data[0], list) else [data]
    memory = env_ids("MOCK_MEMORY_IDS", [ord(c) for c in "## Objectives\nx\n## Facts\nx\n## Identifiers\nx\n## Decisions\nx\n## Pending\nx"])
    bad_ids = env_ids("MOCK_MEMORY_BAD_IDS", [ord("n"), ord("o")])
    bad_left = [int(os.environ.get("MOCK_MEMORY_BAD", "0"))]
    memories = env_ids("MOCK_MEMORIES", None)       # a list of token-id lists, one per memory job in turn (the last repeats)
    n_mem, rest = [0], [[]]
    delay = float(os.environ.get("MOCK_JOB_DELAY", "0"))
    pause = float(os.environ.get("MOCK_TOKEN_S", "0"))
    say("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=mock.strata layers=40 vocab=248320 chunk=256 session_reuse=1 "
        "tier=A vram_ranks=256 host_ranks=0 spec=off images=0 loop=0 vram_experts=10240 host_experts=0 embed_host=0")
    say(f"READY {ctx} stop")
    stop = threading.Event()
    lines, cv, eof = [], threading.Condition(), []
    jobs = {}                                   # id -> cancelled event
    out_lock = threading.Lock()

    def reader():
        for line in sys.stdin:
            if line.startswith("STOP"):
                stop.set()
                continue
            if line.startswith("JSTOP "):
                jid = line.split()[1]
                if record:
                    record.write(line)
                    record.flush()
                if jid in jobs:
                    jobs[jid].set()
                continue
            with cv:
                lines.append(line)
                cv.notify()
        with cv:
            eof.append(True)
            cv.notify()

    threading.Thread(target=reader, daemon=True).start()
    previous, n_gen, share = [], 0, None
    while True:
        with cv:
            while not lines and not eof:
                cv.wait()
            if not lines:
                return 0
            line = lines.pop(0)
        if record:
            record.write(line)
            record.flush()
        if line.startswith("QUIT"):
            return 0
        if line.startswith("JSHARE"):
            share = line.split()[1] if len(line.split()) > 1 else None
            continue
        if line.startswith("JSTAT"):
            say(f"JS running={sum(1 for e in jobs.values() if not e.is_set())} share={share}")
            continue
        if line.startswith("JOB "):
            head, _, tail = line.rstrip("\n").rpartition(" ")
            ids = [int(x) for x in tail.split(",") if x]
            parts = head.split()
            jid, kind = parts[1], parts[2]
            cancelled = jobs[jid] = threading.Event()
            say(f"JACK {jid}")
            t0 = time.monotonic()
            if delay:
                cancelled.wait(delay)
            if kind == "prefill":
                total = len(ids)
                for fed in (total // 2, total):
                    say(f"JP {jid} {fed} {total} {(time.monotonic() - t0) * 1000:.0f}")
                finish = "cancel" if cancelled.is_set() else "stop"
                say(f"JDONE {jid} 0 {total} {(time.monotonic() - t0) * 1000:.0f} {finish}")
            elif kind == "gen":
                if re.search(r"c\d+$", jid[2:]):
                    if os.environ.get("MOCK_EXTEND_BAD") == "1":
                        say(f"JDONE {jid} 0 {len(ids)} {(time.monotonic() - t0) * 1000:.0f} cancel")
                        continue
                    text = rest[0]
                elif bad_left[0] > 0:
                    bad_left[0] -= 1
                    text = bad_ids
                else:
                    text = memories[min(n_mem[0], len(memories) - 1)] if memories else memory
                    n_mem[0] += 1
                made, limit = 0, int(parts[3])
                rest[0] = text[limit:]
                for tok in text[:limit]:
                    if cancelled.is_set():
                        break
                    say(f"JT {jid} {tok}")
                    made += 1
                    if pause:
                        cancelled.wait(pause)
                finish = "cancel" if cancelled.is_set() else "length" if rest[0] else "stop"
                say(f"JDONE {jid} {made} {len(ids)} {(time.monotonic() - t0) * 1000:.0f} {finish}")
            else:
                say(f"JERR {jid} unknown job kind {kind}")
            continue
        if not line.startswith("GEN "):
            say(f"ERR expected: GEN <max_new> [key=value ...] <ids>, got {line.split(' ', 1)[0].strip()}")
            continue
        stop.clear()
        parts = line.split()
        try:
            max_new = int(parts[1])
            ids = [int(x) for x in parts[-1].split(",")]
        except (ValueError, IndexError):
            say("ERR bad GEN line")
            continue
        if len(ids) >= ctx:
            say(f"ERR prompt exceeds context ({len(ids)} of {ctx})")
            continue
        common = 0
        while common < min(len(ids), len(previous)) and ids[common] == previous[common]:
            common += 1
        reused = common if common >= 16 else 0
        previous = ids
        if reused:
            say(f"RESUME {reused}")
        script = scripts[min(n_gen, len(scripts) - 1)] if scripts else [ord("o"), ord("k"), END[0]]
        n_gen += 1
        t0 = time.monotonic()
        say(f"PP {len(ids)} {len(ids)} {(time.monotonic() - t0) * 1000:.0f} 1000.0")
        made, finish = 0, "length"
        for tok in script:
            if stop.is_set():
                finish = "cancel"
                break
            if made >= max_new:
                break
            say(f"T {tok}")
            made += 1
            if tok in END:
                finish = "stop"
                break
        else:
            finish = "stop" if made < max_new else "length"
        if stop.is_set() and finish != "stop":
            finish = "cancel"
        say("STAT decode_tps=60.0 prefill_tps=900.0")
        say(f"DONE {made} {len(ids)} 1.0 1.0 {finish} 0 0 {reused} 0 0")


if __name__ == "__main__":
    sys.exit(main())
