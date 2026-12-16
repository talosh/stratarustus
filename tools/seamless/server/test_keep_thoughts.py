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


if __name__ == "__main__":
    unittest.main(verbosity=2)
