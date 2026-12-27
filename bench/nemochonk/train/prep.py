#!/usr/bin/env python3
"""from the generator's log to texts for nemo_dump: prep.py CONV.jsonl IDS.log OUT [FROM TO]   OUT.seqs, OUT.want (per text: ranges the model wrote)
A conversation's last request holds all of it. Requests whose reply is not in a later one's prompt word for word (its thoughts were dropped) are texts of their own."""
import json, sys
conv = [json.loads(l) for l in open(sys.argv[1])]; reqs = []
for l in open(sys.argv[2]):
    n, ids = l.split(" "); reqs.append((int(n), [int(v) for v in ids.split(",")]))
a, b = (int(v) for v in sys.argv[4:6]) if len(sys.argv) > 5 else (0, len(conv))
CONTEXT = 1024; texts = []; lost = 0; made = 0; first = conv[a - 1]["requests"] if a else 0
def spans(ids):
    o = []; s = None
    for i, t in enumerate(ids):
        nxt = ids[i + 1] if i + 1 < len(ids) else None
        if t in (4, 8) and nxt not in (7, 3, None): s = i + 1
        elif t == 2 and s is not None: o.append((s, i + 1)); s = None
        elif t in (3, 7) and s is not None: s = None
    if s is not None and s < len(ids): o.append((s, len(ids)))
    return o
for c in conv[a:b]:
    mine = reqs[first:c["requests"]]; first = c["requests"]; made += sum(len(i) - n for n, i in mine)
    if not mine: continue
    held = []
    for r, (n, ids) in enumerate(mine):
        later = [m[1] for m in mine[r + 1:]]
        # (the server ends long thoughts itself: such a request goes on in the next one but for its last few tokens)
        if any(l[:max(len(ids) - 64, n)] == ids[:max(len(ids) - 64, n)] and len(l) > len(ids) for l in later): continue
        # what this one adds to the texts already taken; a reply that is there again without its thoughts ends the same way
        ends = lambda x, y: (tuple(ids[max(x, y - 24):y]), tuple(ids[x:min(y, x + 24)]))
        new = [(x, y) for x, y in spans(ids) if not set(ends(x, y)) & set(held)]
        for x, y in new: held += ends(x, y)
        if new: texts.append((ids, new))
rows = want = 0
with open(sys.argv[3] + ".seqs", "w") as f, open(sys.argv[3] + ".want", "w") as g:
    for ids, sp in texts:
        keep = []
        for s, e in sp:
            s0 = max(0, s - CONTEXT)
            if keep and s0 <= keep[-1][1]: keep[-1][1] = e
            else: keep.append([s0, e])
        if not keep: continue
        f.write(",".join(f"{s}-{e}" for s, e in keep) + " " + " ".join(map(str, ids)) + "\n"); g.write(",".join(f"{s}-{e}" for s, e in sp) + "\n"); rows += sum(e - s for s, e in keep); want += sum(e - s for s, e in sp)
print(f"{b - a} conversations, {made} tokens written; {len(texts)} texts of {sum(len(t[0]) for t in texts)} tokens; to store {rows} rows, {want} of them the model's")
