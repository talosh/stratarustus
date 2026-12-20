"""python3 test_keep_thoughts.py  (no engine, no GPU)"""
import os
import tempfile
import types
import unittest

import seamless as sc


def conversation(steps):
    out = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    for n in range(1, steps + 1):
        out += [{"role": "assistant", "content": f"a{n}", "reasoning_content": f"t{n}"}, {"role": "tool", "content": f"r{n}"}]
    return out


def thoughts(messages):
    return [m["reasoning_content"] for m in messages if m.get("reasoning_content")]


class KeepThoughts(unittest.TestCase):
    def make(self, keep=None):
        os.environ["STRATA_SEAMLESS_DIR"] = tempfile.mkdtemp()
        os.environ["STRATA_SEAMLESS"] = "off"  # no worker thread
        os.environ.pop("STRATA_SEAMLESS_KEEP_THOUGHTS", None)
        if keep is not None:
            os.environ["STRATA_SEAMLESS_KEEP_THOUGHTS"] = str(keep)
        self.rendered = []

        def encode(msgs, tools, kw, store):
            self.rendered.append(msgs)
            return list(range(20))

        svc = types.SimpleNamespace(encode_prompt=encode, ctx=147456, max_context=147456,
                                    reported_ctx=lambda: 147456, engine=types.SimpleNamespace(max_context=147456))
        return sc.Seamless(svc)

    def compacted(self, s, orig, keep=2):
        memory = {"role": "user", "content": sc.MEMORY_INTRO + "m"}
        s.records = [{"key": sc.prefix_hashes(orig)[3], "k": 4, "strip_to": sc.strip_point(orig, keep),
                      "replacement": [orig[0], memory], "created": 0}]
        return memory

    def test_nothing_is_left_out_between_compactions(self):
        s = self.make()
        for n in range(1, 12):
            orig = conversation(n)
            self.assertEqual(s.view(orig), orig)

    def test_a_compaction_keeps_the_newest_two(self):
        s, orig = self.make(), conversation(6)
        memory = self.compacted(s, orig)
        view = s.view(orig)
        self.assertEqual(view[1], memory)
        self.assertEqual(thoughts(view), ["t5", "t6"])
        self.assertEqual(orig, conversation(6))

    def test_after_it_the_prompt_only_grows(self):
        s, orig = self.make(), conversation(6)
        self.compacted(s, orig)
        before = s.view(orig)
        for later in (7, 8, 12):
            view = s.view(conversation(later))
            self.assertEqual(view[:len(before)], before)
            before = view

    def test_strip_point(self):
        orig = conversation(6)
        self.assertEqual(thoughts(sc.strip_thoughts(orig, 0, sc.strip_point(orig, 1))), ["t6"])
        self.assertEqual(sc.strip_point(orig, 0), 0)
        self.assertEqual(sc.strip_point(conversation(2), 2), 0)

    def test_the_request_decides_how_many(self):
        s = self.make()
        for header, want in (("1", 1), ("4", 4), ("0", 0), ("nonsense", 2), (None, 2)):
            headers = {"X-Strata-Seamless": "1"}
            if header is not None:
                headers["X-Strata-Keep-Thoughts"] = header
            s.wanted(headers, {})
            self.assertEqual(s._keep(), want, header)

    def test_old_records_still_apply(self):
        s, orig = self.make(), conversation(6)
        self.compacted(s, orig)
        del s.records[0]["strip_to"]
        self.assertEqual(thoughts(s.view(orig)), ["t2", "t3", "t4", "t5", "t6"])

    def test_the_hash_ignores_thinking(self):
        orig = conversation(6)
        self.assertEqual(sc.prefix_hashes(orig), sc.prefix_hashes(sc.strip_thoughts(orig, 0, 99)))


class Ev:
    def __init__(self, kind, text=None, call=None):
        self.kind, self.text, self.call = kind, text, call


class Prewarm(unittest.TestCase):
    make = KeepThoughts.make

    def on(self):
        s = self.make()
        s.prewarm = True
        return s

    def test_two_thoughts_on_every_request(self):
        s = self.on()
        for n in range(3, 12):
            self.assertEqual(thoughts(s.view(conversation(n))), [f"t{n-1}", f"t{n}"])

    def test_off_by_default(self):
        s = self.make()
        self.assertFalse(s.prewarm)
        self.assertEqual(s.view(conversation(6)), conversation(6))

    def test_keep_zero_leaves_everything(self):
        s = self.on()
        s.wanted({"X-Strata-Seamless": "1", "X-Strata-Keep-Thoughts": "0"}, {})
        self.assertEqual(s.view(conversation(6)), conversation(6))

    def test_reply_message(self):
        call = type("C", (), {"id": "c1", "name": "quote", "arguments": {"n": 3}})
        m = sc.reply_message([Ev("reasoning", "hm "), Ev("reasoning", "ok"), Ev("content", "look"), Ev("tool_call", call=call)])
        self.assertEqual(m, {"role": "assistant", "content": "look", "reasoning_content": "hm ok",
                             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "quote", "arguments": '{"n": 3}'}}]})

    def follow(self, events, ctx={"seq": 0}):
        import threading
        s, seen, ran = self.on(), [], threading.Event()
        s._read_ahead = lambda c, ev: (seen.append(ev), ran.set())
        s.local.ctx = ctx
        out = list(s._followed(iter(events)))
        ran.wait(0.5)
        return out, seen

    def test_events_pass_unchanged_and_a_finished_reply_is_followed(self):
        ev = [("event", Ev("content", "hi")), ("done", {"finish": "stop"})]
        out, seen = self.follow(ev)
        self.assertEqual(out, ev)
        self.assertEqual(len(seen), 1)

    def test_a_cut_reply_is_not_followed(self):
        for fin in ("length", "cancel"):
            self.assertEqual(self.follow([("done", {"finish": fin})])[1], [])

    def test_a_request_that_did_not_opt_in_is_not_followed(self):
        self.assertEqual(self.follow([("done", {"finish": "stop"})], ctx=None)[1], [])



class StablePart(unittest.TestCase):
    """SC144-3: what the background reads is never changed by a later request's thought trimming."""

    def test_stops_before_the_oldest_held_thought(self):
        conv = sc.trim_thoughts(conversation(6), 2)
        part = sc.stable_part(conv, 2)
        self.assertEqual(thoughts(part), [])
        self.assertEqual(conv[len(part)].get("reasoning_content"), "t5")

    def test_a_later_view_starts_with_it(self):
        for later in range(6, 12):
            part = sc.stable_part(sc.trim_thoughts(conversation(6), 2), 2)
            view = sc.trim_thoughts(conversation(later), 2)
            self.assertEqual(view[:len(part)], part, later)

    def test_keep_zero_reads_everything(self):
        conv = conversation(4)
        self.assertEqual(sc.stable_part(conv, 0), conv)

    def test_no_thoughts(self):
        conv = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
        self.assertEqual(sc.stable_part(conv, 2), conv)


class Pace(unittest.TestCase):
    """SC144-2: the paced share."""

    def job(self, s, now, age, state="COMPACTING", made=0, fed=0, total=0, bg_s=0.0, n_view=45000):
        import time as _t
        return types.SimpleNamespace(tokens=[0] * made, total=total, fed=fed, n_view=n_view, state=state, bg_s=bg_s,
                                     t0=_t.monotonic() - age, now=now)

    def make(self, ctx):
        os.environ["STRATA_SEAMLESS_DIR"] = tempfile.mkdtemp()
        os.environ["STRATA_SEAMLESS"] = "off"
        svc = types.SimpleNamespace(encode_prompt=None, engine=types.SimpleNamespace(max_context=ctx, proc=None))
        s = sc.Seamless(svc)
        s.pace_set = -1e9
        return s

    def test_slack_gives_the_floor_and_tight_gives_more(self):
        import time as _t
        roomy = self.make(147456)
        a = roomy._paced(self.job(roomy, 46000, 30), _t.monotonic())
        tight = self.make(98304)
        b = tight._paced(self.job(tight, 60000, 300, made=1000, bg_s=20.0), _t.monotonic())
        self.assertEqual(a, roomy.pace_min)
        self.assertGreater(b, a)
        self.assertLessEqual(b, tight.pace_max)

    def test_past_the_target_gives_the_cap(self):
        import time as _t
        s = self.make(98304)
        self.assertEqual(s._paced(self.job(s, 73000, 400, made=500, bg_s=60.0), _t.monotonic()), s.pace_max)

    def test_rebuild_nearly_done_relaxes(self):
        import time as _t
        s = self.make(98304)
        w = s._paced(self.job(s, 55000, 200, state="REBUILDING", made=4096, fed=40000, total=44000, bg_s=80.0), _t.monotonic())
        self.assertEqual(w, s.pace_min)

if __name__ == "__main__":
    unittest.main(verbosity=2)
