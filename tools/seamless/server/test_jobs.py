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


if __name__ == "__main__":
    unittest.main(verbosity=2)
