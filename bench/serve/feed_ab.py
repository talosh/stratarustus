#!/usr/bin/env python3
"""Live feed (feed=N / start=1): the same script on two engines must give the same lines, and the answer after a feed must equal
the answer to the same prompt read in one go.

    MD=<model dir> GPU_LOCK=<lock> python3 bench/serve/feed_ab.py <old strata-wm> <new strata-wm>
"""
import sys

import vision_text_ab as v


def script():
    p = v.ids("ctx-1900")
    q = v.ids("l4-prose")
    j = lambda x: ",".join(map(str, x))
    whole = p[:700] + q
    out = [f"GEN 48 logprobs=5 {j(whole)}",                # 0: in one go
           f"GEN 1 feed=64 {j(q[:20])}",                   # not a continuation, no start=1: ERR
           f"GEN 1 feed=64 start=1 {j(p[:600])}"]          # replaces the conversation; longer than N: chunks
    out += [f"GEN 1 feed=64 {j(p[:n])}" for n in (601, 603, 611, 640, 700)]   # a few live tokens at a time: windows
    out += [f"GEN 1 feed=64 {j(p[:650])}",                 # already in the context
            f"GEN 48 logprobs=5 {j(whole)}",               # the answer after the feed
            f"GEN 24 temperature=0.7 top_k=20 seed=7 {j(whole + [198, 785])}"]
    return out


def main():
    v.script = script
    res = [v.run(exe, [])[1] for exe in sys.argv[1:3]]
    same = res[0] == res[1]
    print(f"old vs new: {len(res[0])} / {len(res[1])} lines, {'IDENTICAL' if same else 'DIFFERENT'}")
    ok = same
    for n, r in zip(("old", "new"), res):
        groups, cur = [], []
        for l in r:
            cur.append(l)
            if l.startswith("DONE"):
                groups.append(cur)
                cur = []
        t = [[l.split()[1] for l in g if l.startswith("T ")] for g in groups]
        err = any(l.startswith("ERR") for l in groups[1])
        eq = len(t[0]) > 0 and t[0] == t[9]
        ok &= eq and err
        print(f"{n}: {len(groups)} requests; foreign feed refused: {err}; answer after the feed equals one go: {eq} ({len(t[0])} tokens)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
