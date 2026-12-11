#!/usr/bin/env python3
"""Q6F-J: serve robustness suite. Every scenario ends with a request whose ids must equal a cold run of the same prompt
on the same server (a 1-token unrelated prompt in between drops the state and its checkpoints), and every request must
end with DONE (no ERR, no engine exit).

usage: robust_test.py <doc .tokens> <out json> [--exe ...] [--max-context N] [--env K=V ...] [--only S1,S2]
Scenarios:
  S1  1-, 2-, 3-token prompts
  S2  STOP during prefill at 3 points, resume with the same prompt
  S3  STOP during prefill, resume with a shorter prompt (a prefix of the original plus a different question)
  S4  chat turn 2 rewriting turn 1 (checkpoint restore); then a turn diverging before the checkpoint (fresh)
  S5  STOP during decode, then the prompt + emitted ids as the next prompt: deterministic replay (decoded history is
      decode arithmetic, so it is not compared with a cold prefill of the same ids)
  S6  seeded sampling (temperature 0.8, top_p 0.95, seed 7) restored vs cold
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
import proto  # noqa: E402
import tok_ids  # noqa: E402

TK = os.environ.get("TK", "")  # host-specific: set TK
IM_START, IM_END = 248045, 248046


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("out")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--max-context", type=int, default=40000)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--only", default="")
    ap.add_argument("--log", default="/dev/null")
    ap.add_argument("--new", type=int, default=32)
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    tk = tok_ids.load(TK)
    enc = tk.encode
    nl = enc("\n")
    doc = [int(x) for x in open(a.doc).read().split(",")][1:]
    doc = doc[: a.max_context - 2048]

    def turn(role, ids):
        return [IM_START] + enc(role) + nl + ids + [IM_END] + nl

    hdr = [IM_START] + enc("assistant") + nl + enc("<think>\n\n</think>\n\n")
    env = dict(kv.split("=", 1) for kv in a.env)
    results = []

    with proto.Engine(exe=a.exe, max_context=a.max_context, env=env, log=a.log, extra_args=["--no-embed"]) as en:
        def ok(r):
            return r["done"] is not None and r["err"] is None

        def cold(ids, n=a.new, opts=""):
            en.gen(enc("Hello"), 1)
            return en.gen(ids, n, opts)

        def record(name, passed, **kw):
            results.append({"scenario": name, "pass": bool(passed), **kw})
            print(f"{name}: {'PASS' if passed else 'FAIL'} {json.dumps(kw)[:300]}", flush=True)

        # prefill speed estimate for STOP timing
        p_full = turn("user", doc + enc("\n\nWhat is this code for? One sentence.")) + hdr
        r0 = cold(p_full)
        pf_s = float(r0["done"][2]) / 1e3 if r0["done"] else 30.0
        ref_full = r0["tokens"]

        if not only or "S1" in only:
            for k in (1, 2, 3):
                r = en.gen(enc("The quick brown fox jumps")[:k], 8)
                record(f"S1-{k}tok", ok(r) and len(r["tokens"]) > 0, done=r["done"], err=r["err"])
        if not only or "S2" in only:
            for frac in (0.15, 0.5, 0.9):
                en.gen(enc("Hello"), 1)
                en.stop_after(pf_s * frac)
                r1 = en.gen(p_full, a.new)
                r2 = en.gen(p_full, a.new)
                passed = ok(r1) and ok(r2) and r2["tokens"] == ref_full
                record(f"S2-stop{int(frac * 100)}", passed, stop_done=r1["done"], resume=r2["resume"], same=r2["tokens"] == ref_full, done=r2["done"])
        if not only or "S3" in only:
            en.gen(enc("Hello"), 1)
            en.stop_after(pf_s * 0.5)
            r1 = en.gen(p_full, a.new)
            fed = int(r1["pp"][-1][0]) if r1["pp"] else 0
            short = turn("user", doc[: max(fed + 64, int(len(doc) * 0.6))] + enc("\n\nWhich language is this? One word.")) + hdr
            r2 = en.gen(short, a.new)
            c = cold(short)
            record("S3-shorter", ok(r1) and ok(r2) and r2["tokens"] == c["tokens"], fed=fed, resume=r2["resume"], same=r2["tokens"] == c["tokens"],
                   acc=(r2["done"][5:7] if r2["done"] else None), acc_cold=(c["done"][5:7] if c["done"] else None))
        if not only or "S4" in only:
            sys_t = turn("system", enc("You are terse."))
            t1 = sys_t + turn("user", doc + enc("\n\nWhat is this?")) + hdr
            en.gen(enc("Hello"), 1)
            r1 = en.gen(t1, a.new)
            t2 = sys_t + turn("user", doc + enc("\n\nWhat is this?")) + turn("assistant", enc("Code.")) + turn("user", enc("Which language?")) + hdr
            r2 = en.gen(t2, a.new)
            c2 = cold(t2)
            record("S4-restore", ok(r1) and ok(r2) and r2["tokens"] == c2["tokens"] and r2["resume"] is not None, resume=r2["resume"], ttft=r2["ttft_s"],
                   ttft_cold=c2["ttft_s"], same=r2["tokens"] == c2["tokens"])
            # back to turn 2, then a prompt diverging inside the document (before any checkpoint): fresh
            en.gen(t2, a.new)
            t3 = sys_t + turn("user", doc[: len(doc) // 2] + enc("\n\nWhat is this?")) + hdr
            r3 = en.gen(t3, a.new)
            c3 = cold(t3)
            record("S4-diverge-early", ok(r3) and r3["tokens"] == c3["tokens"], resume=r3["resume"], same=r3["tokens"] == c3["tokens"])
        if not only or "S5" in only:
            # decoded ids enter the state through decode arithmetic (int8 activations), a cold run prefills them
            # (two-plane): the two states legitimately differ, so S5 checks that the decode-then-extend path is
            # deterministic (a replay with max_new = the emitted count) and records the divergence from cold.
            p_long = turn("user", doc + enc("\n\nExplain this code in great detail, file by file, at least 1500 words.")) + hdr
            en.gen(enc("Hello"), 1)
            en.stop_after(pf_s + 1.5)
            r1 = en.gen(p_long, 2000)
            k = len(r1["tokens"])
            ext = p_long + r1["tokens"] + enc("\n\nGo on.")
            r2 = en.gen(ext, a.new)
            en.gen(enc("Hello"), 1)
            r1b = en.gen(p_long, k)
            r2b = en.gen(ext, a.new)
            c = cold(ext)
            same_cold = next((i for i, (x, y) in enumerate(zip(r2["tokens"], c["tokens"])) if x != y), None)
            record("S5-stop-decode", ok(r1) and ok(r2) and (r1["done"] or [""] * 5)[4] == "cancel" and r1b["tokens"] == r1["tokens"] and r2b["tokens"] == r2["tokens"],
                   emitted=k, fin=(r1["done"] or [None] * 5)[4], resume=r2["resume"], replay_same=r2b["tokens"] == r2["tokens"],
                   first_diff_vs_cold=same_cold)
        if not only or "S6" in only:
            opts = "temperature=0.8 top_p=0.95 seed=7"
            sys_t = turn("system", enc("You are terse."))
            t1 = sys_t + turn("user", doc + enc("\n\nWhat is this?")) + hdr
            en.gen(enc("Hello"), 1)
            en.gen(t1, a.new, opts)
            t2 = sys_t + turn("user", doc + enc("\n\nWhat is this?")) + turn("assistant", enc("Code.")) + turn("user", enc("Write a haiku about it.")) + hdr
            r2 = en.gen(t2, a.new, opts)
            c2 = cold(t2, a.new, opts)
            record("S6-sampled-restore", ok(r2) and r2["tokens"] == c2["tokens"], resume=r2["resume"], same=r2["tokens"] == c2["tokens"])
    allp = all(r["pass"] for r in results)
    json.dump({"env": env, "max_context": a.max_context, "doc_tokens": len(doc), "results": results, "all_pass": allp, "time": time.time()}, open(a.out, "w"), indent=1)
    print("ALL PASS" if allp else "FAILURES")
    sys.exit(0 if allp else 1)


if __name__ == "__main__":
    main()
