#!/usr/bin/env python3
"""Q6F-I1: prompt-end checkpoint test (L6: restored == cold) and incremental-turn timing.

A chat whose second turn rewrites the first assistant turn (as templates do when they drop reasoning) no longer extends
the fed tokens. With checkpoints the engine rewinds to the position after the first turn's last <|im_start|> and feeds
only the difference; without them (or cold) it re-reads everything. The restored and cold second turns must emit the
same greedy ids.

usage: ckpt_test.py <doc .tokens file> <out json> [--exe target/q6f/release/strata-wm] [--max-context N] [--new 48]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
import proto  # noqa: E402
import tok_ids  # noqa: E402

TK = os.environ.get("TK", "/home/agent/Strata-data-qwen4/packs/qwen4-35b-a3b-ud-q6_k_xl/tokenizer")
IM_START, IM_END = 248045, 248046


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("out")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--max-context", type=int, default=0)
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--log", default="/dev/null")
    a = ap.parse_args()
    tk = tok_ids.load(TK)
    enc = tk.encode
    doc = [int(x) for x in open(a.doc).read().split(",")][1:]  # drop BOS
    nl = enc("\n")

    def turn(role, ids):
        return [IM_START] + enc(role) + nl + ids + [IM_END] + nl

    sys_t = turn("system", enc("You are a careful assistant for a software team."))
    q1 = turn("user", doc + enc("\n\nSummarise what the code above is for, in two sentences."))
    hdr = [IM_START] + enc("assistant") + nl
    turn1 = sys_t + q1 + hdr  # prompt 1 ends with the assistant header (+ empty think block as templates do)
    turn1 = turn1 + enc("<think>\n\n</think>\n\n")
    ctx = a.max_context or (len(turn1) + 4096)
    res = {"doc_tokens": len(doc), "turn1_tokens": len(turn1), "max_context": ctx}
    with proto.Engine(exe=a.exe, max_context=ctx, log=a.log, extra_args=["--no-embed"]) as en:
        r1 = en.gen(turn1, a.new)
        ans1 = r1["tokens"]
        res["turn1"] = {"done": r1["done"], "ttft_s": r1["ttft_s"], "tail": en.log_tail()[-6:]}
        # turn 2: the template rewrites turn 1's assistant message (a short fixed answer instead of the generated one)
        turn2 = sys_t + q1 + turn("assistant", enc("It is an inference engine.")) + turn("user", enc("Name one file and what it does.")) + hdr
        turn2 = turn2 + enc("<think>\n\n</think>\n\n")
        r2 = en.gen(turn2, a.new)
        res["turn2_restored"] = {"done": r2["done"], "resume": r2["resume"], "ttft_s": r2["ttft_s"], "tokens": r2["tokens"], "tail": en.log_tail()[-6:]}
        # an unrelated prompt drops the state and its checkpoints; then turn 2 cold
        en.gen(enc("Hello"), 2)
        en.log_tail()
        r3 = en.gen(turn2, a.new)
        res["turn2_cold"] = {"done": r3["done"], "resume": r3["resume"], "ttft_s": r3["ttft_s"], "tokens": r3["tokens"], "tail": en.log_tail()[-6:]}
    same = r2["tokens"] == r3["tokens"]
    res["identical"] = same
    res["first_diff"] = next((i for i, (x, y) in enumerate(zip(r2["tokens"], r3["tokens"])) if x != y), None)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"turn1 {len(turn1)} tokens ttft {r1['ttft_s']:.2f} s; turn2 restored resume={r2['resume']} ttft {r2['ttft_s']:.2f} s; "
          f"cold ttft {r3['ttft_s']:.2f} s; identical={same} (first diff {res['first_diff']}); answer1 {tk.decode(ans1[:24])!r}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
