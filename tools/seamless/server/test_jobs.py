"""python3 test_jobs.py  (no engine, no GPU): when a compaction is planned, what it keeps, what happens to its job"""
import os
import tempfile
import threading
import time
import types
import unittest

import seamless as sc

CTX = 147456


def words(n, tag="w"):
    return " ".join([tag] * n)


def step(n, size=200):
    """One tool call and its result, about `size` tokens."""
    return [{"role": "assistant", "content": f"step {n}",
             "tool_calls": [{"id": f"call-{n}", "type": "function", "function": {"name": "sh", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"call-{n}", "content": words(size)}]


def task(steps, text="Port the parser to the new API and keep the tests green.", size=200):
    out = [{"role": "system", "content": "s"}, {"role": "user", "content": text}]
    for n in range(steps):
        out += step(n, size)
    return out


def encode(msgs, tools, kw, store=False):
    return [w for m in msgs for w in [m["role"], *sc._text(m).split()]]


class Base(unittest.TestCase):
    def setUp(self):
        os.environ["STRATA_SEAMLESS_DIR"] = tempfile.mkdtemp()
        os.environ["STRATA_SEAMLESS"] = "off"  # no worker thread: the tests step it
        for k in ("STRATA_SEAMLESS_PREWARM", "STRATA_SEAMLESS_KEEP_THOUGHTS"):
            os.environ.pop(k, None)
        self.sent = []
        stdin = types.SimpleNamespace(write=lambda l: self.sent.append(l.rstrip("\n")), flush=lambda: None)
        engine = types.SimpleNamespace(max_context=CTX, wlock=threading.Lock(), proc=types.SimpleNamespace(stdin=stdin))
        tok = types.SimpleNamespace(encode=lambda t: t.split(), decode=lambda ids: "".join(map(chr, ids)))
        svc = types.SimpleNamespace(encode_prompt=encode, tok=tok, engine=engine, fifo=threading.Lock())
        self.s = sc.Seamless(svc)
        self.s.mode = "opt-in"

    def request(self, orig):
        view = self.s.view(orig)
        self.s.observe(orig, view, None, {}, len(encode(view, None, {})))
        return view

    def finish(self):
        """Run the planned job to its commit, answering for the engine."""
        s = self.s
        s._step()
        j = s.job
        self.assertEqual(j.state, "COMPACTING")
        memory = "## Objectives\n- port the parser\n## Facts\n- none\n## Identifiers\n- none\n## Decisions\n- none\n## Pending\n- go on"
        for c in memory:
            s.on_line(f"JT {j.jid} {ord(c)}")
        s.on_line(f"JDONE {j.jid} 1 1 1 stop")
        s._step()
        self.assertEqual(j.state, "REBUILDING")
        s.on_line(f"JDONE {j.jid} 0 1 1 length")
        s._step()
        self.assertIsNone(s.job)


class MidTask(Base):
    def assert_whole_calls(self, view):
        calls = {c["id"] for m in view for c in m.get("tool_calls") or []}
        results = {m["tool_call_id"] for m in view if m["role"] == "tool"}
        self.assertEqual(calls, results)

    def test_one_prompt_and_500_tool_calls_is_compacted(self):
        orig = task(500)
        self.request(orig)
        self.assertIsNotNone(self.s.job)
        self.finish()
        view = self.s.view(orig)
        self.assertEqual(view[0], orig[0])
        self.assertTrue(view[1]["content"].startswith(sc.MEMORY_INTRO))
        self.assertEqual(view[2], orig[1])
        self.assertEqual(view[3]["role"], "assistant")
        self.assert_whole_calls(view)
        self.assertEqual(view[3:], orig[-len(view[3:]):])
        self.assertLess(len(encode(view, None, {})), self.s.start)

    def test_again_and_again(self):
        orig, n, compactions = task(0), 0, 0
        for _ in range(900):
            orig = orig + step(n, 800)
            n += 1
            view = self.request(orig)
            self.assertLess(len(encode(view, None, {})), 60000)
            if self.s.job is not None:
                self.finish()
                compactions += 1
                self.s.last_end = 0.0
        self.assertGreater(compactions, 10)
        view = self.s.view(orig)
        self.assertEqual(sum(1 for m in view if m == orig[1]), 1)
        self.assertEqual(sum(1 for m in view if str(m["content"]).startswith(sc.MEMORY_INTRO)), 1)

    def test_a_compacted_conversation_starts_the_next_one_later(self):
        s = self.s
        orig = task(500)
        self.request(orig)
        self.finish()
        after = s.records[-1]["shadow_tokens"]
        self.assertEqual(s._start_at(orig), s.start)       # off: as before
        s.grow, s.start_max = 20480, s.start + 16384
        self.assertEqual(s._start_at(orig), max(s.start, min(after + 20480, s.start_max)))
        self.assertEqual(s._start_at(task(3)), s.start)    # another conversation has no compaction yet
        s.records[-1]["shadow_tokens"] = s.start
        self.assertEqual(s._start_at(orig), s.start_max)
        s.last_end = 0.0
        self.assertIsNone(s.job)
        view = self.request(orig)
        self.assertLess(len(encode(view, None, {})), s.start_max)
        self.assertIsNone(s.job)

    def test_the_time_spent_reading_counts_as_work(self):
        s = self.s
        s.gen_tps, s.pf_tps = 160.0, 1900.0
        self.assertAlmostEqual(s._pace_need((47500, 16), (55100, 6128), 25.1), 67.3, delta=0.5)
        self.assertAlmostEqual(s._pace_need((0, 0), (1900, 160), 60.0), 2.0)
        self.assertAlmostEqual(s._pace_need((19, 0), (1900, 160), 60.0), 8.0)

    def test_the_newest_thing_the_user_said_is_the_one_kept(self):
        later = {"role": "user", "content": "Actually, leave the lexer alone."}
        orig = task(20) + [later] + [m for n in range(100, 500) for m in step(n)]
        self.request(orig)
        self.finish()
        self.assertEqual(self.s.view(orig)[2], later)

    def test_a_user_message_in_the_recent_part_is_still_the_boundary(self):
        later = {"role": "user", "content": "And now the docs."}
        orig = task(300) + [later] + [m for n in range(1000, 1030) for m in step(n)]
        self.request(orig)
        self.finish()
        view = self.s.view(orig)
        self.assertEqual(view[2], later)
        self.assertEqual(len(view), 2 + 61)

    def test_parallel_calls_stay_together(self):
        orig = task(0)
        for n in range(120):
            ids = [f"p{n}-{k}" for k in range(3)]
            orig.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "type": "function", "function": {"name": "sh", "arguments": "{}"}} for i in ids]})
            orig += [{"role": "tool", "tool_call_id": i, "content": words(200)} for i in ids]
        self.request(orig)
        self.finish()
        self.assert_whole_calls(self.s.view(orig))

    def test_a_long_prompt_alone_is_no_reason(self):
        orig = task(12, text=words(30000), size=1400)
        self.assertIsNone(self.s._boundary(orig[:6], 1))

    def test_the_header_counts_the_replaced_originals(self):
        orig = task(500)
        self.request(orig)
        self.finish()
        view = self.s.view(orig)
        k = len(orig) - len(view[3:])
        self.assertIn(f"replaced={k};", self.s.header(orig, view, 1))
        other = [{"role": "user", "content": "hello"}]
        self.assertEqual(self.s.header(other, self.s.view(other), 1), "on")


class Limits(Base):
    """UP5K-4 and UP5K-5 (production log 2026-12-21..23)"""

    def test_a_memory_that_meets_its_limit_goes_on(self):
        self.request(task(500))
        s = self.s
        s._step()
        j = s.job
        prompt = self.sent[-1].split()[-1]
        for c in "## Objectives\n- port\n## Facts\n- none\n## Identifiers\n- none\n## Decisions\n- no":
            s.on_line(f"JT {j.jid} {ord(c)}")
        s.on_line(f"JDONE {j.jid} 1 1 1 length")
        s._step()
        self.assertEqual((j.state, j.extends, j.jid), ("COMPACTING", 1, "sc1sc1"))
        line = self.sent[-1].split()
        self.assertEqual(line[:4], ["JOB", "sc1sc1", "gen", str(s.mem_tokens // 2)])
        self.assertTrue(line[-1].startswith(prompt + ",") and len(line[-1]) > len(prompt))
        for c in "ne\n## Pending\n- go on":
            s.on_line(f"JT {j.jid} {ord(c)}")
        s.on_line(f"JDONE {j.jid} 1 1 1 stop")
        s._step()
        self.assertEqual(j.state, "REBUILDING")
        self.assertTrue(j.memory.endswith("## Decisions\n- none\n## Pending\n- go on"))

    def test_it_is_continued_twice_at_most(self):
        self.request(task(500))
        s = self.s
        s._step()
        j = s.job
        for _ in range(3):
            for c in "## Objectives\n## Facts\n## Decisions\n":
                s.on_line(f"JT {j.jid} {ord(c)}")
            s.on_line(f"JDONE {j.jid} 1 1 1 length")
            s._step()
        self.assertEqual((j.extends, j.state), (2, "REBUILDING"))

    def test_no_job_from_a_view_that_a_compaction_has_overtaken(self):
        orig = task(500)
        self.request(orig)
        old = self.s.view(orig)                               # a request arrives; its prompt takes seconds to make
        self.finish()                                         # meanwhile the compaction lands
        self.s.min_gap = 0
        self.s.observe(orig, old, None, {}, len(encode(old, None, {})))
        self.assertIsNone(self.s.job)
        for n in range(500, 900):                             # a later request has the new view: planned as before
            orig = orig + step(n)
        self.request(orig)
        self.assertIsNotNone(self.s.job)


class Unusable(Base):
    def running(self):
        orig = task(500)
        self.request(orig)
        self.s._step()
        self.assertEqual(self.s.job.state, "COMPACTING")
        return orig, self.s.job

    def short(self):
        return [{"role": "user", "content": "hello"}]

    def test_a_client_side_summary_cancels_the_job(self):
        orig, j = self.running()
        rewritten = [orig[0], {"role": "user", "content": "summary of the work so far"}] + orig[-40:]
        self.request(rewritten)
        self.assertIsNone(self.s.job)
        self.assertIn(f"JSTOP {j.jid}", self.sent)
        self.assertEqual(self.s.stats["cancelled"], 1)
        self.assertEqual(self.s.stats["failed"], 0)

    def test_the_rewritten_conversation_gets_the_next_job_at_once(self):
        orig, j = self.running()
        rewritten = [orig[0], {"role": "user", "content": "summary"}] + orig[2:]
        self.request(rewritten)
        self.assertIsNotNone(self.s.job)
        self.assertIsNot(self.s.job, j)
        self.s._step()                                    # the engine has not confirmed the stop yet
        self.assertEqual(self.s.job.state, "PLANNED")
        self.s.on_line(f"JDONE {j.jid} 0 0 1 cancel")
        self.s._step()
        self.assertEqual(self.s.job.state, "COMPACTING")

    def test_shortened_old_output_cancels_it(self):
        orig, j = self.running()
        rewritten = [dict(m) for m in orig]
        rewritten[3]["content"] = "[shortened]"
        self.request(rewritten)
        self.assertIsNot(self.s.job, j)
        self.assertEqual(self.s.stats["cancelled"], 1)

    def test_a_change_after_the_cut_does_not(self):
        orig, j = self.running()
        changed = [dict(m) for m in orig]
        changed[-1]["content"] = "a retried result"
        self.request(changed)
        self.assertIs(self.s.job, j)
        self.assertIs(j.latest, changed)

    def test_another_conversation_does_not(self):
        orig, j = self.running()
        self.request(self.short())
        other = task(0, text="something else entirely")
        for n in range(500):
            a, r = step(n)
            a["tool_calls"][0]["id"] = r["tool_call_id"] = f"other-{n}"
            other += [a, r]
        self.request(other)
        self.assertIs(self.s.job, j)

    def test_a_silent_conversation_gives_up_the_slot_when_it_is_needed(self):
        orig, j = self.running()
        j.seen -= self.s.orphan_s + 1
        self.request(self.short())
        self.assertIs(self.s.job, j)
        self.request([{"role": "user", "content": words(50000)}])
        self.assertIsNot(self.s.job, j)
        self.assertEqual(self.s.stats["cancelled"], 1)

    def test_still_followed_after_a_catch_up(self):
        orig, j = self.running()
        j.src = orig + step(9000)
        longer = j.src + step(9001)
        self.request(longer)
        self.assertIs(j.latest, longer)


class Pace(Base):
    def shares(self):
        out = [l for l in self.sent if l.startswith("JSHARE")]
        self.sent.clear()
        return out

    def test_by_how_full_the_context_is(self):
        s = self.s
        s._pace()
        self.assertEqual(self.shares(), [])
        orig = task(500)
        self.request(orig)
        j = s.job
        s._pace()
        self.assertEqual(self.shares(), [])                # planned: nothing runs yet
        j.state = "COMPACTING"
        for tokens, want in ((50000, []), (90000, ["JSHARE 0.5"]), (95000, []), (115000, ["JSHARE 0.75"]),
                             (70000, ["JSHARE 0.25"])):
            j.now = tokens
            s._pace()
            self.assertEqual(self.shares(), want, tokens)

    def test_restored_when_the_job_is_gone(self):
        s = self.s
        self.request(task(500))
        s.job.state, s.job.now = "REBUILDING", 140000
        s._pace()
        s._cancel(s.job, "test")
        s._pace()
        self.assertEqual(self.shares(), ["JSHARE 0.75", "JSHARE 0.25"])

    def test_a_restarted_engine_is_told_again(self):
        s = self.s
        self.request(task(500))
        s.job.state, s.job.now = "REBUILDING", 140000
        s._pace()
        s.svc.engine.proc = types.SimpleNamespace(stdin=s.svc.engine.proc.stdin)
        s._pace()
        self.assertEqual(self.shares(), ["JSHARE 0.75"] * 2)


class Overflow(ValueError):
    def __init__(self, prompt):
        super().__init__("too long")
        self.prompt = prompt


class Wait(Base):
    def setUp(self):
        super().setUp()
        self.s.hold = 90000
        self.beats = []
        self.cancel = threading.Event()

    def prepare(self, view):
        ids = encode(view, None, {})
        if len(ids) > 120000:
            raise Overflow(len(ids))
        return ids, False, 100

    def call(self, orig, answer=True):
        def engine():
            s = self.s
            while answer and not self.stop.is_set():
                with s.lock:
                    j = s.job
                    if j is not None:
                        s._step()
                        if j.state == "COMPACTING":
                            memory = "## Objectives\n- port\n## Facts\n- none\n## Identifiers\n- none\n## Decisions\n- none\n## Pending\n- go on"
                            for c in memory:
                                s.on_line(f"JT {j.jid} {ord(c)}")
                            s.on_line(f"JDONE {j.jid} 1 1 1 stop")
                self.stop.wait(0.05)
        self.stop = threading.Event()
        t = threading.Thread(target=engine)
        t.start()
        try:
            view = self.s.view(orig)
            return self.s.prepared(orig, view, self.prepare, None, {}, self.cancel, self.beats.append)
        finally:
            self.stop.set()
            t.join()

    def test_a_short_prompt_does_not_wait(self):
        orig = task(250)
        view, (ids, _, _) = self.call(orig, answer=False)
        self.assertIs(view, orig)
        self.assertIsNotNone(self.s.job)
        self.assertEqual(self.beats, [])

    def test_a_nearly_full_prompt_waits_and_comes_back_compacted(self):
        orig = task(500)
        view, (ids, _, _) = self.call(orig)
        self.assertLess(len(ids), self.s.start)
        self.assertTrue(view[1]["content"].startswith(sc.MEMORY_INTRO))
        self.assertEqual(self.beats[:1], [0])
        self.assertIn("replaced=", self.s.header(orig, view, len(ids)))

    def test_a_prompt_that_does_not_fit_waits_too(self):
        orig = task(700)
        with self.assertRaises(Overflow):
            self.prepare(orig)
        view, (ids, _, _) = self.call(orig)
        self.assertLess(len(ids), self.s.start)

    def test_after_the_timeout_it_goes_on_as_it_is(self):
        self.s.wait_s = 0.3
        orig = task(500)
        view, (ids, _, _) = self.call(orig, answer=False)
        self.assertIs(view, orig)

    def test_after_the_timeout_an_overflow_is_still_an_overflow(self):
        self.s.wait_s = 0.3
        with self.assertRaises(Overflow):
            self.call(task(700), answer=False)

    def test_a_client_that_leaves_ends_the_wait(self):
        self.cancel.set()
        orig = task(500)
        view, _ = self.call(orig, answer=False)
        self.assertIs(view, orig)

    def test_a_job_that_fails_ends_the_wait(self):
        s = self.s
        def fail():
            with s.lock:
                s._fail(s.job, "test")
        self.beats = type("L", (list,), {"append": lambda _, x: threading.Timer(0.2, fail).start()})()
        orig = task(500)
        view, _ = self.call(orig, answer=False)
        self.assertIs(view, orig)

    def test_another_conversations_job_is_not_waited_for(self):
        other = task(500, text="someone else's task")
        for m in other:
            for c in m.get("tool_calls") or []:
                c["id"] = "other-" + c["id"]
            if "tool_call_id" in m:
                m["tool_call_id"] = "other-" + m["tool_call_id"]
        self.request(other)
        orig = task(500)
        view, _ = self.call(orig, answer=False)
        self.assertIs(view, orig)
        self.assertEqual(self.beats, [])


class TooLong(Base):
    """A history that does not fit a summary prompt either."""
    def setUp(self):
        super().setUp()
        s = self.s
        s.ctx, s.mem_tokens = 30000, 400
        self.limit = s.ctx - 600 - 512
        self.prompts = []
        inner = s.svc.encode_prompt

        def spy(msgs, tools, kw, store=False):
            self.last = msgs[0]["content"]
            return inner(msgs, tools, kw, store)

        s.svc.encode_prompt = spy
        send = s._send

        def sent(line):
            if " gen " in line:
                self.prompts.append(self.last)
            send(line)

        s._send = sent

    def answer(self, text=None):
        j = self.s.job
        text = text or f"## Objectives\n- part{len(self.prompts)}done\n## Facts\n- none\n## Identifiers\n- none\n## Decisions\n- none\n## Pending\n- go on"
        for c in text:
            self.s.on_line(f"JT {j.jid} {ord(c)}")
        self.s.on_line(f"JDONE {j.jid} 1 1 1 stop")
        self.s._step()

    def plan(self, orig):
        self.request(orig)
        self.s._step()
        j = self.s.job
        while j.state == "COMPACTING":
            self.assertLess(len(self.prompts), 40)
            self.answer()
        return j

    def test_every_message_is_summarised_once_in_prompts_that_fit(self):
        import re
        j = self.plan(task(500))
        self.assertGreater(len(self.prompts), 2)
        seen = []
        for p in self.prompts:
            self.assertLessEqual(len(p.split()) + 1, self.limit)
            seen += [int(x) for x in re.findall(r"^(?:<history>\n)?\[m(\d+)\] ", p, re.M)]
        self.assertEqual(seen, list(range(1, j.b_view)))

    def test_each_pass_is_given_the_memory_so_far(self):
        self.plan(task(500))
        self.assertNotIn("<previous>\n#", self.prompts[0])
        for k, p in enumerate(self.prompts[1:], 1):
            self.assertIn(f"part{k}done", p)

    def test_the_last_memory_is_the_one_kept(self):
        j = self.plan(task(500))
        self.assertIn(f"part{len(self.prompts)}done", j.memory)
        self.assertEqual(j.state, "REBUILDING")

    def test_the_passes_are_even(self):
        self.plan(task(500))
        sizes = [len(p.split()) for p in self.prompts]
        self.assertGreater(min(sizes), max(sizes) / 2)

    def test_a_history_that_fits_is_one_pass(self):
        self.s.ctx = CTX
        self.plan(task(500))
        self.assertEqual(len(self.prompts), 1)

    def test_one_message_larger_than_the_context(self):
        big = [{"role": "assistant", "content": "", "tool_calls": [{"id": "big", "type": "function", "function": {"name": "sh", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "big", "content": "FIRSTWORD " + words(80000) + " LASTWORD"}]
        orig = task(0) + big + [m for n in range(120) for m in step(n)]
        self.plan(orig)
        cut = [p for p in self.prompts if "characters left out here" in p]
        self.assertEqual(len(cut), 1)
        self.assertIn("FIRSTWORD", cut[0])
        self.assertIn("LASTWORD", cut[0])
        for p in self.prompts:
            self.assertLessEqual(len(p.split()) + 1, self.limit)

    def test_a_bad_pass_fails_the_job(self):
        self.request(task(500))
        self.s._step()
        self.answer()
        self.answer("no sections at all")
        self.assertIsNone(self.s.job)
        self.assertEqual(self.s.records, [])
        self.assertEqual(self.s.stats["failed"], 1)

    def test_the_time_limit_is_per_pass(self):
        s = self.s
        self.request(task(500))
        s._step()
        s.job.t0 -= s.max_s + 100
        s._step()
        self.assertIsNotNone(s.job)
        s.job.t_pass -= s.max_s + 1
        s._step()
        self.assertIsNone(s.job)

    def test_a_waiting_request_waits_on_while_passes_finish(self):
        s = self.s
        s.wait_s = 0.6
        orig = task(500)
        self.request(orig)
        s._step()
        stop = threading.Event()

        def engine():
            while not stop.wait(0.4):
                with s.lock:
                    if s.job is not None and s.job.state == "COMPACTING":
                        self.answer()

        t = threading.Thread(target=engine)
        t.start()
        t0 = time.monotonic()
        try:
            self.assertTrue(s._wait(orig, threading.Event(), lambda _: None))
        finally:
            stop.set()
            t.join()
        self.assertGreater(time.monotonic() - t0, s.wait_s)


class PointsBack(Base):
    GOOD = "## Objectives\n- port the parser\n## Facts\n- codes 1, 2\n## Identifiers\n- none\n## Decisions\n- none\n## Pending\n- go on"
    BACK = GOOD.replace("codes 1, 2", "codes 1 through 48 as recorded previously")

    def write(self, j, memory):
        for c in memory:
            self.s.on_line(f"JT {j.jid} {ord(c)}")
        self.s.on_line(f"JDONE {j.jid} 1 1 1 stop")
        self.s._step()

    def second(self):
        """A conversation that already has a memory, and the job for its next compaction."""
        orig = task(300)
        self.request(orig)
        self.finish()
        orig += [m for n in range(300, 600) for m in step(n)]
        self.request(orig)
        self.s._step()
        self.assertEqual(self.s.job.state, "COMPACTING")
        self.assertTrue(self.s.job.prev)
        return self.s.job

    def jobs(self):
        return [l.split() for l in self.sent if l.startswith("JOB ") and l.split()[2] == "gen"]

    def test_it_is_written_again_with_another_seed(self):
        j = self.second()
        self.write(j, self.BACK)
        self.assertEqual(j.state, "COMPACTING")
        a, b = self.jobs()[-2:]
        self.assertNotEqual(a[1], b[1])
        self.assertNotEqual([w for w in a if w.startswith("seed=")], [w for w in b if w.startswith("seed=")])
        self.assertEqual(a[-1], b[-1])                       # the same prompt
        self.write(j, self.GOOD)
        self.assertEqual(j.state, "REBUILDING")
        self.assertEqual(j.memory, self.GOOD)

    def test_the_second_one_is_taken_as_it_is(self):
        j = self.second()
        self.write(j, self.BACK)
        self.write(j, self.BACK)
        self.assertEqual(j.state, "REBUILDING")
        self.assertEqual(self.s.stats["failed"], 0)

    def test_words_the_old_memory_already_had_do_not_count(self):
        self.assertEqual(sc.points_back(self.BACK, self.BACK), "")
        self.assertEqual(sc.points_back(self.BACK, ""), "")
        self.assertEqual(sc.points_back(self.GOOD, self.GOOD), "")
        self.assertTrue(sc.points_back(self.BACK, self.GOOD))
        lost = self.GOOD + "\n- benchmark table omitted here for space but was present in prior memory"
        self.assertTrue(sc.points_back(lost, self.GOOD))
        self.assertEqual(sc.points_back(self.GOOD + "\n- not a bug [m55 from previous memory]", self.GOOD), "")


def plain_chain(messages):
    import hashlib
    out, h = [], b""
    for m in messages:
        h = hashlib.sha256(h + sc._canon(m).encode("utf-8")).digest()
        out.append(h.hex())
    return out


class HashCache(unittest.TestCase):
    """T069: the hash chain of a conversation is taken over from the last request, not computed again."""

    def setUp(self):
        sc._CHAINS.clear()

    def test_same_as_the_plain_chain(self):
        a = task(200)
        self.assertEqual(sc.prefix_hashes(a), plain_chain(a))
        b = a + step(200) + step(201)
        self.assertEqual(sc.prefix_hashes(b), plain_chain(b))                 # a continuation
        c = [dict(m) for m in b]
        c[100] = dict(c[100], content="changed")
        self.assertEqual(sc.prefix_hashes(c), plain_chain(c))                 # a rewrite in the middle
        self.assertEqual(sc.prefix_hashes(b[:150]), plain_chain(b[:150]))     # a shorter list
        self.assertEqual(sc.prefix_hashes(task(5)), plain_chain(task(5)))     # short lists skip the cache

    def test_only_what_is_new_is_hashed(self):
        a = task(300)
        sc.prefix_hashes(a)
        calls = []
        real = sc._canon
        sc._canon = lambda m: (calls.append(1), real(m))[1]
        try:
            b = [dict(m) for m in a] + step(300)             # a new parse of the same history plus a turn
            self.assertEqual(sc.prefix_hashes(b), plain_chain(b))
        finally:
            sc._canon = real
        self.assertEqual(len(calls), 2 + len(b))             # the 2 new messages here, then plain_chain's own pass

    def test_fields_the_hash_ignores_do_not_matter(self):
        a = task(100)
        sc.prefix_hashes(a)
        b = [dict(m, reasoning_content="thinking") for m in a]
        self.assertEqual(sc.prefix_hashes(b), plain_chain(a))

    def test_a_changed_message_changes_the_rest(self):
        a = task(100)
        h = sc.prefix_hashes(a)
        b = [dict(m) for m in a]
        b[50]["content"] = "other"
        hb = sc.prefix_hashes(b)
        self.assertEqual(hb[:50], h[:50])
        self.assertTrue(all(x != y for x, y in zip(hb[50:], h[50:])))

    def test_a_message_changed_after_it_was_hashed_does_not_poison_the_cache(self):
        parts = [{"type": "text", "text": "look"}, {"type": "image", "source": "strata-tool-media:x"}]
        a = task(60)
        a[10] = {"role": "user", "content": parts}
        ha = sc.prefix_hashes(a)
        parts[1].clear()
        parts[1].update(type="text", text="[image omitted]")      # what the server's prepare() does to such a part
        b = task(60)
        b[10] = {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "text", "text": "[image omitted]"}]}
        self.assertEqual(sc.prefix_hashes(b), plain_chain(b))
        self.assertNotEqual(sc.prefix_hashes(b)[10], ha[10])

    def test_other_conversations_keep_their_place(self):
        a, b = task(100, text="one"), task(100, text="two")
        sc.prefix_hashes(a)
        sc.prefix_hashes(b)
        self.assertEqual(len(sc._CHAINS), 2)
        c = [dict(m) for m in a] + step(100)
        self.assertEqual(sc.prefix_hashes(c), plain_chain(c))
        self.assertEqual(len(sc._CHAINS), 2)                 # a's conversation was continued, not added


class Bases(Base):
    """T069: after a compaction the client may send only the messages after the first k, with the base's key."""

    def setUp(self):
        sc._CHAINS.clear()
        super().setUp()

    def compacted(self):
        orig = task(300)
        self.request(orig)
        self.finish()
        orig += step(300)
        view = self.request(orig)
        self.assertTrue(self.s.local.replaced)
        return orig, view

    def base_of(self, orig):
        k = self.s.local.replaced
        return {"key": sc.prefix_hashes(orig[:k])[-1], "k": k}

    def test_the_header_carries_the_key(self):
        orig, view = self.compacted()
        base = self.base_of(orig)
        h = self.s.header(orig, view, 1234)
        self.assertIn(f"replaced={base['k']}", h)
        self.assertIn(f"base={base['key']}", h)

    def test_the_view_is_the_same_with_the_whole_history_or_the_tail(self):
        orig, view = self.compacted()
        base = self.base_of(orig)
        grown = orig + step(301) + [{"role": "user", "content": "and now"}]
        whole = self.s.view(self.s.expand({}, grown))
        tail = grown[base["k"]:]
        sc._CHAINS.clear()
        partial = self.s.view(self.s.expand({"strata_base": base}, tail))
        self.assertEqual(partial, whole)
        self.assertEqual(self.s.local.replaced, base["k"])
        self.assertEqual(self.s.local.base_key, base["key"])

    def test_the_hash_chain_agrees_with_the_whole_history(self):
        orig, _ = self.compacted()
        base = self.base_of(orig)
        grown = orig + step(301)
        full = sc.prefix_hashes(grown)
        sc._CHAINS.clear()
        virtual = self.s.expand({"strata_base": base}, grown[base["k"]:])
        self.assertEqual(len(virtual), len(grown))
        part = sc.prefix_hashes(virtual)
        self.assertEqual(part[base["k"] - 1:], full[base["k"] - 1:])
        self.assertTrue(all(x is None for x in part[:base["k"] - 1]))

    def test_a_job_planned_from_a_tail_matches_one_from_the_whole(self):
        orig, _ = self.compacted()
        base = self.base_of(orig)
        grown = orig + [m for n in range(301, 700) for m in step(n)]
        virtual = self.s.expand({"strata_base": base}, grown[base["k"]:])
        view = self.s.view(virtual)
        self.s.observe(virtual, view, None, {}, len(encode(view, None, {})))
        j = self.s.job
        self.assertIsNotNone(j)
        self.assertGreater(j.b_orig, base["k"])
        self.assertEqual(j.cut_key, sc.prefix_hashes(grown[:j.b_orig])[-1])    # the key the whole history would give
        self.s._step()
        self.assertEqual(j.state, "COMPACTING")
        self.assertTrue(j.prev)                                                # the previous memory is in the summary prompt

    def test_an_unknown_base_is_refused(self):
        orig, _ = self.compacted()
        with self.assertRaises(sc.BaseLost):
            self.s.expand({"strata_base": {"key": "0" * 64, "k": 5}}, orig[5:])
        for bad in ({"key": "abc", "k": 5}, {"key": "0" * 64, "k": 0}, {"key": "0" * 64, "k": True}, "x", {}):
            with self.assertRaises(sc.BaseLost):
                self.s.expand({"strata_base": bad}, orig)

    def test_without_a_base_nothing_changes(self):
        orig, _ = self.compacted()
        self.assertIs(self.s.expand({}, orig), orig)
        self.assertIs(self.s.expand({"strata_base": None}, orig), orig)

    def test_a_record_that_went_away_is_noticed_in_the_view(self):
        orig, _ = self.compacted()
        base = self.base_of(orig)
        virtual = self.s.expand({"strata_base": base}, orig[base["k"]:])
        self.s.records.clear()
        with self.assertRaises(sc.BaseLost):
            self.s.view(virtual)


if __name__ == "__main__":
    unittest.main(verbosity=2)
