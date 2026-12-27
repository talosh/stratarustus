#!/usr/bin/env python3
"""conversations of shadowpa0327/NemoChonk-Nano-QAD-SelfOutputs (the released model's own samples, T = 1, min_p 0.005) as texts to store the states of:
qad.py OUT ROWS SEED PART PARTS FILE.parquet ..   OUT.seqs, OUT.want; PART of PARTS: which conversations, so that sets never share one"""
import sys, zlib, random, collections, pyarrow.parquet as pq
out, most, seed, part, parts = sys.argv[1], *map(int, sys.argv[2:6]); R = random.Random(seed * 1000 + part); CTX = 512
# chance of taking a conversation: long mathematics is over half of the tokens, the service writes code, prose and calls
TAKE = dict(nemotron_math_v2=.25, cascade_rl_math=.25, cascade2_mopd=.4, nemotron_cp_python=.7, nemotron_science_mcq=.4, nemotron_science_rqa=.4, cascade2_stem_mcqa=.4)
def spans(ids):
    o = []; a = None
    for i, t in enumerate(ids):
        if t in (4, 8) and a is None: a = i
        elif t in (3, 7): a = None
        elif t == 2 and a is not None: o.append((a, i + 1)); a = None
    if a is not None and a < len(ids) - 1: o.append((a, len(ids)))
    return o
todo = [(f, g) for f in sys.argv[6:] for g in range(pq.ParquetFile(f).metadata.num_row_groups)]; R.shuffle(todo); all_ = sum(pq.ParquetFile(f).metadata.row_group(g).num_rows for f, g in todo); took = []; n = 0; kinds = collections.Counter(); read = 0
for f, g in todo:
    # every group gives its share, any of its conversations
    rows = pq.ParquetFile(f).read_row_group(g, columns=["id", "source", "reasoning_effort", "turns"]); ix = list(range(rows.num_rows)); R.shuffle(ix); quota = n + most * rows.num_rows / all_
    for i in ix:
        if n >= quota: break
        r = rows.slice(i, 1).to_pylist()[0]
        h = zlib.crc32(("x" + r["id"]).encode())
        if h % parts != part or R.random() > TAKE.get(r["source"], 1.): continue
        t = r["turns"][-1]; ids = t["prompt_token_ids"] + t["completion_token_ids"]; cut = R.choice((2048, 3072, 4096, 6144, 10240)); ids = ids[:cut]; sp = spans(ids)
        if not sp or sum(b - a for a, b in sp) < 64: continue
        ranges = []
        for a, b in sp:
            a = max(0, a - CTX)
            if ranges and a <= ranges[-1][1]: ranges[-1][1] = b
            else: ranges.append([a, b])
        took.append((ids, ranges, sp)); n += sum(b - a for a, b in ranges); kinds[r["source"], r["reasoning_effort"]] += sum(b - a for a, b in sp); read += len(ids)
R.shuffle(took)
with open(out + ".seqs", "w") as f, open(out + ".want", "w") as g:
    for ids, ranges, sp in took: f.write(",".join(f"{a}-{b}" for a, b in ranges) + " " + " ".join(map(str, ids)) + "\n"); g.write(",".join(f"{a}-{b}" for a, b in sp) + "\n")
by = collections.Counter(); ef = collections.Counter()
for (s, e), v in kinds.items(): by[s] += v; ef[e] += v
w = sum(ef.values()); print(len(took), "texts,", read, "tokens to read,", n, "rows to store,", w, "count;", " ".join("%s %.0f%%" % (k, 100 * v / w) for k, v in ef.most_common()), "|", " ".join("%s %.0f%%" % (k, 100 * v / w) for k, v in by.most_common(12)))
