"""python3 test_pictures.py  (no engine, no GPU): the read-ahead and the background read of a view with pictures."""
import os
import tempfile
import types
import unittest
from pathlib import Path

import seamless as sc

PAD = 999                                                    # the one pad a text rendering holds per picture


def images_of(messages):                                     # as serve/frontend.py's
    return [i["source"] for m in messages if isinstance(m.get("content"), list) for i in m["content"] if i.get("type") == "image"]


def text(t):
    return {"role": "user", "content": t}


PICTURE = {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image", "source": "x"}]}


class Service:
    pass


class Pictures(unittest.TestCase):
    def make(self, cells=4):
        os.environ["STRATA_SEAMLESS_DIR"] = tempfile.mkdtemp()
        os.environ["STRATA_SEAMLESS"] = "off"
        dir_ = Path(tempfile.mkdtemp())
        emb = types.SimpleNamespace(path=None, keys=None)

        def encode(msgs, tools, kw, store=True):
            out = []
            for m in msgs:
                c = m.get("content")
                if isinstance(c, list):
                    out += [1, PAD]
                else:
                    out += [ord(ch) for ch in str(c)]
            return out

        def prepare(msgs, tools, kw, cancel=None):
            ids = []
            for t in encode(msgs, tools, kw):
                ids += [PAD] * cells if t == PAD else [t]
            p = dir_ / "req.sve"
            p.write_bytes(b"x")
            emb.path, emb.keys = p, ["ab" * 8]
            return ids, False, 1

        svc = Service()                                      # this module's: images_of is looked up where the class is
        svc.__dict__.update(encode_prompt=encode, prepare=prepare, embeddings=emb, max_context=147456,
                            engine=types.SimpleNamespace(max_context=147456))
        s = sc.Seamless(svc)
        return s, svc, dir_

    def test_text_view_is_left_as_it_was(self):
        s, svc, _ = self.make()
        view = [text("abc")]
        ids, emb, keys = s._with_pictures({"tools": None, "kw": {}}, view, [1, 2, 3, 4], 3)
        self.assertEqual((ids, emb, keys), ([1, 2, 3], None, None))

    def test_pictures_are_expanded_and_cut_at_the_same_place(self):
        s, svc, _ = self.make(cells=4)
        view = [PICTURE, text("hello")]
        probe = svc.encode_prompt(view, None, {})
        cut = len(probe) - 2
        ids, emb, keys = s._with_pictures({"tools": None, "kw": {}}, view, probe, cut)
        self.assertEqual(ids.count(PAD), 4)
        self.assertEqual(ids, [1, PAD, PAD, PAD, PAD] + [ord(c) for c in "hel"])
        self.assertTrue(emb.exists())
        self.assertEqual(keys, ["ab" * 8])
        self.assertIsNone(svc.embeddings.path)               # ours to delete now, not the next request's

    def test_background_read_stops_before_the_first_picture(self):
        msgs = [{"role": "system", "content": "s"}, text("go"), {"role": "assistant", "content": "a",
                "tool_calls": [{"id": "1"}]}, {"role": "tool", "content": [{"type": "image", "source": "y"}]}, text("z")]
        self.assertEqual(sc.before_pictures(msgs), msgs[:2])              # not between a call and its result
        self.assertEqual(sc.before_pictures(msgs[:3]), msgs[:3])
        self.assertEqual(sc.before_pictures([PICTURE]), [])


if __name__ == "__main__":
    unittest.main()
