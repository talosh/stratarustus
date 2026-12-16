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

    def test_default_is_two(self):
        self.assertEqual(thoughts(self.make().view(conversation(6))), ["t5", "t6"])

    def test_one_and_off(self):
        self.assertEqual(thoughts(self.make(1).view(conversation(6))), ["t6"])
        orig = conversation(6)
        self.assertIs(self.make(0).view(orig), orig)

    def test_only_thinking_is_removed_and_the_original_is_untouched(self):
        orig = conversation(6)
        view = self.make().view(orig)
        self.assertEqual([m["content"] for m in view], [m["content"] for m in orig])
        self.assertEqual(orig, conversation(6))
        self.assertEqual(sc.prefix_hashes(view), sc.prefix_hashes(orig))

    def test_the_request_decides(self):
        s = self.make()
        for header, want in (("1", ["t6"]), ("4", ["t3", "t4", "t5", "t6"]), ("0", [f"t{n}" for n in range(1, 7)]),
                             ("nonsense", ["t5", "t6"]), (None, ["t5", "t6"])):
            headers = {"X-Strata-Seamless": "1"}
            if header is not None:
                headers["X-Strata-Keep-Thoughts"] = header
            s.wanted(headers, {})
            self.assertEqual(thoughts(s.view(conversation(6))), want, header)

    def test_background_read_follows_the_request(self):
        s = self.make()
        for keep, last in ((1, "r5"), (4, "r2"), (0, "r6")):
            self.rendered.clear()
            s._stable_ids(types.SimpleNamespace(tools=None, kw={}, keep=keep), conversation(6))
            self.assertEqual(self.rendered[0][-2]["content"], last, keep)

    def test_across_user_messages(self):
        orig = conversation(3) + [{"role": "user", "content": "next cycle"}]
        self.assertEqual(thoughts(self.make().view(orig)), ["t2", "t3"])

    def test_on_top_of_a_compaction(self):
        s, orig = self.make(), conversation(6)
        memory = {"role": "user", "content": sc.MEMORY_INTRO + "m"}
        s.records = [{"key": sc.prefix_hashes(orig)[3], "k": 4, "replacement": [orig[0], memory], "created": 0}]
        view = s.view(orig)
        self.assertEqual(view[1], memory)
        self.assertEqual(thoughts(view), ["t5", "t6"])

    def test_trimming_alone_is_not_reported_as_a_compaction(self):
        s, orig = self.make(), conversation(6)
        self.assertEqual(s.header(orig, s.view(orig), 100), "on")

    def test_background_read_stops_before_the_oldest_kept_thought(self):
        s = self.make()
        s._stable_ids(types.SimpleNamespace(tools=None, kw={}), conversation(6))
        read = self.rendered[0][:-1]
        self.assertEqual(thoughts(read), [])
        self.assertEqual(read[-1]["content"], "r4")
        for later in (6, 7, 9):  # still the start of what later requests send
            self.assertEqual(s.view(conversation(later))[:len(read)], read)


if __name__ == "__main__":
    unittest.main(verbosity=2)
