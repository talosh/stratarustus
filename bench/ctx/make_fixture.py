#!/usr/bin/env python3
"""C7: reproducible, redistributable long-context fixtures (docs/CONTEXT_256K.md).

The haystack is the pinned upstream Strata source tree (MIT, THIRD_PARTY_NOTICES.md), files in sorted path order,
each under a "// file: <path>" header. Needles are short facts ("The access code for vault <name> is <number>.")
inserted at given depth fractions, between files. The prompt ends with a question about one needle, so a greedy
continuation can be checked for the right number. The token ids are not committed; regenerate them with this script.

usage: make_fixture.py <tokenizer dir> <out.tokens> <n_tokens> [--needles 0.05,0.5,0.95] [--ask 1] [--seed 7]
Writes <out.tokens> (comma-separated ids, BOS first, like the other fixtures) and <out.tokens>.json (needles, the
expected answer, positions).
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/oracle"))
import tok_ids  # noqa: E402

VAULTS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tok")
    ap.add_argument("out")
    ap.add_argument("n", type=int)
    ap.add_argument("--needles", default="0.05,0.5,0.95")
    ap.add_argument("--ask", type=int, default=1, help="index of the needle the question asks about")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    tk = tok_ids.load(a.tok)
    rng = random.Random(a.seed)
    depths = [float(x) for x in a.needles.split(",") if x]
    needles = [(d, VAULTS[i % len(VAULTS)], rng.randrange(10000, 99999)) for i, d in enumerate(depths)]
    q = needles[a.ask]
    question = f"\n\nQuestion: what is the access code for vault {q[1]}? Answer: the access code for vault {q[1]} is"
    budget = a.n - 1 - len(tk.encode(question))
    src = ROOT / "upstream/strata"
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix in {".cpp", ".hpp", ".cu", ".cuh", ".py", ".md", ".h"})
    # tokens per file (encode once), then the files that fit the budget with the needles between them
    ids, meta, placed = [], [], 0
    for f in files:
        if len(ids) >= budget:
            break
        while placed < len(needles) and len(ids) >= needles[placed][0] * budget:
            d, v, num = needles[placed]
            meta.append({"depth": d, "vault": v, "code": num, "pos": len(ids) + 1})
            ids += tk.encode(f"\n\nNote: the access code for vault {v} is {num}.\n\n")
            placed += 1
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        ids += tk.encode(f"// file: {f.relative_to(src)}\n{text}\n")
    ids = ids[:budget]
    while placed < len(needles):  # depths near 1.0 land at the end of the haystack
        d, v, num = needles[placed]
        enc = tk.encode(f"\n\nNote: the access code for vault {v} is {num}.\n\n")
        ids = ids[: budget - len(enc)]
        meta.append({"depth": d, "vault": v, "code": num, "pos": len(ids) + 1})
        ids += enc
        placed += 1
    out = [2] + ids + tk.encode(question)
    Path(a.out).write_text(",".join(map(str, out)))
    Path(a.out + ".json").write_text(json.dumps({"n": len(out), "needles": meta, "ask": a.ask, "answer": q[2], "seed": a.seed}, indent=1))
    print(f"{a.out}: {len(out)} tokens; asks vault {q[1]} -> {q[2]}")


if __name__ == "__main__":
    main()
