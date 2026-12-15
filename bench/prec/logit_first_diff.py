#!/usr/bin/env python3
"""PP-12: per-position bytewise comparison of two ref-forward logit dumps: first differing position, and whether every
earlier row is byte-identical. usage: logit_first_diff.py <dirA> <dirB>"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "oracle"))
from kl import read_logits
A, B = (read_logits(os.path.join(d, "logits.bin")) for d in sys.argv[1:3])
ps = sorted(set(A) & set(B))
diff = [p for p in ps if A[p].tobytes() != B[p].tobytes()]
print(f"{len(ps)} common positions {ps[0]}..{ps[-1]}: " + ("all rows byte-identical" if not diff else f"{len(diff)} differ, first at position {diff[0]} (rows before it byte-identical)"))
