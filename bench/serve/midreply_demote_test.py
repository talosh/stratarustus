#!/usr/bin/env python3
"""SC144-11: a background job that arrives during a reply can demote the foreground's promoted KV (short check).

usage: midreply_demote_test.py <strata-wm> <trunk.gguf> <ple.gguf> <out.json> [--ctx N]

  1. measure: the foreground reads 30K tokens (promoted KV); JSTAT's free memory is read.
  2. test, WM_BG_MIN_FREE_MB = that + 150: reference GEN of the 30K prompt (300 tokens, greedy); then the same GEN
     again with a prefill job sent after its 20th token. Before SC144-11 the job is refused (the state is out of reach
     during a reply); with it the KV is demoted, the job runs and the reply finishes from paged KV. Then a GEN of the
     job's prompt + tail adopts its session.
Fixtures as bg_test.py ($FX).
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402
from demote_test import free_mib  # noqa: E402


def main():
    exe, trunk, ple, out = sys.argv[1:5]
    ctx = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 147456
    big = bt.tokens(f"{bt.FX}/mix-32k.tokens")[:30000]
    src = bt.tokens(f"{bt.FX}/src/src-8k.tokens")
    mix = bt.tokens(f"{bt.FX}/mix-8k.tokens")
    B, tail = mix[2000:5000] + src[:1000], src[1000:1200]
    R = {"ctx": ctx}
    e = bt.Eng(exe, trunk, ple, ctx, dict(os.environ, WM_BG_MIN_FREE_MB="0", _LOG=out + ".measure.log"))
    try:
        e.gen(big, 8)
        R["measure_js"] = e.stat()
    finally:
        e.close()
    R["min_free_mb"] = need = free_mib(R["measure_js"]) + 150
    e = bt.Eng(exe, trunk, ple, ctx, dict(os.environ, WM_BG_MIN_FREE_MB=str(need), _LOG=out + ".log"))
    try:
        ref = e.gen(big, 300)
        e.gen(B, 0, "prefill=1")  # another conversation in between: the next GEN of big reads it again
        e.send("GEN 300  " + ",".join(map(str, big)))
        log, n = [], [0]

        def tok(l):
            n[0] += l.startswith("T ")
            return n[0] >= 20 or l.startswith(("DONE ", "ERR"))
        e.until(tok, keep=log, what="20 tokens")
        e.send("JOB d1 prefill " + ",".join(map(str, B)))
        e.until(lambda l: l.startswith(("DONE ", "ERR")), keep=log, what="the end of the reply")
        jl = [l for _, l in log if l.startswith("J")]
        if not any(l.split()[:1] in (["JDONE"], ["JERR"]) for l in jl):
            jl += e.until(lambda l: l.split()[:1] in (["JDONE"], ["JERR"]), what="JDONE d1")
        ids = [int(l.split()[1]) for _, l in log if l.startswith("T ")]
        got = e.gen(B + tail, 16)
        diff = next((i for i, (a, b) in enumerate(zip(ids, ref["ids"])) if a != b), None)
        R["result"] = {"reply_tokens": len(ids), "job": [l for l in jl if l.split()[1] == "d1"][-1],
                       "job_ran": any(l.startswith("JDONE d1") for l in jl), "adopt_resume": got["resume"],
                       "expect_resume": len(B) - 1, "first_diff_vs_resident_ref": diff, "ref_tps": ref["decode_tps"]}
    finally:
        e.close()
    lg = open(out + ".log").read()
    R["demoted_lines"] = [l for l in lg.splitlines() if "demoted" in l]
    R["oom"] = "out of memory" in lg.lower() or "illegal memory" in lg.lower()
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["result"]), "demoted:", len(R["demoted_lines"]), "oom:", R["oom"])


if __name__ == "__main__":
    main()
