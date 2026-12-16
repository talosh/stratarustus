"""python3 test_jobs.py  (no engine, no GPU): when a compaction is planned, what it keeps, what happens to its job"""
import os
import tempfile
import threading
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
