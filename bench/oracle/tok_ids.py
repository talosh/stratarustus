#!/usr/bin/env python3
"""Tokenize text with upstream's tokenizer of record (terminal/tools/strata_tokenizer.py), the same construction
as terminal/serve/server.py. Prints comma-separated ids. Run with upstream/.venv/bin/python.

usage: tok_ids.py <pack tokenizer dir> <text | @file>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "upstream/strata/terminal/tools"))
import strata_tokenizer as ST  # noqa: E402


def load(tdir):
    t = Path(tdir)
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (t / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((t / "token_type.json").read_text())
    cfg = json.loads((t / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None,
                        normalizer=cfg.get("normalizer"))


if __name__ == "__main__":
    text = sys.argv[2]
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    print(",".join(str(i) for i in load(sys.argv[1]).encode(text)))
