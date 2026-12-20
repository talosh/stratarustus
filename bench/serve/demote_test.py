#!/usr/bin/env python3
"""SC144-7: a background session refused for memory demotes a promoted foreground KV (short check, real model).

usage: demote_test.py <strata-wm> <trunk.gguf> <ple.gguf> <out.json> [--ctx N]

Two engine starts (greedy throughout):
  1. measure: the foreground reads 30K tokens of mix-32k (its KV is promoted); JSTAT's free memory is read.
  2. test, with WM_BG_MIN_FREE_MB = that free memory + 150 MiB: the reference (foreground holding B, then B + tail),
     the 30K foreground again (promoted), then a prefill job of B. Before SC144-7 the job is refused (JERR memory);
     with it the foreground KV is demoted, the job runs, and GEN B + tail adopts its session with the reference ids.
     Then the 30K foreground once more (it reads again and decodes).
Fixtures as bg_test.py ($FX).
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402


def free_mib(js):
    m = re.search(r"free=(\d+),(\d+)", js)
    return min(int(m.group(1)), int(m.group(2))) if m else None


def main():
    exe, trunk, ple, out = sys.argv[1:5]
    ctx = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 147456
    big = bt.tokens(f"{bt.FX}/mix-32k.tokens")[:30000]
    src = bt.tokens(f"{bt.FX}/src/src-8k.tokens")
    mix = bt.tokens(f"{bt.FX}/mix-8k.tokens")
    B = mix[2000:5000] + src[:1000]
    tail = src[1000:1200]
    R = {"ctx": ctx}
    env = dict(os.environ, WM_BG_MIN_FREE_MB="0", _LOG=out + ".measure.log")
    e = bt.Eng(exe, trunk, ple, ctx, env)
    try:
        e.gen(big, 8)
        R["measure_js"] = e.stat()
    finally:
        e.close()
    need = free_mib(R["measure_js"]) + 150
    R["min_free_mb"] = need
    env = dict(os.environ, WM_BG_MIN_FREE_MB=str(need), _LOG=out + ".log")
    e = bt.Eng(exe, trunk, ple, ctx, env)
    try:
        e.gen(B, 0, "prefill=1")
        ref = e.gen(B + tail, 48)
        fg = e.gen(big, 8)
        R["js_before_job"] = e.stat()
        jr = e.job("JOB d1 prefill " + ",".join(map(str, B)))
        R["job"] = jr[-1]
        R["js_after_job"] = e.stat()
        got = e.gen(B + tail, 48)
        again = e.gen(big, 8)
        R["result"] = {"job_ran": jr[-1].startswith("JDONE"), "adopted_same_ids": got["ids"] == ref["ids"],
                       "resume": got["resume"], "expect_resume": len(B) - 1,
                       "fg_ids_same_after": again["ids"] == fg["ids"], "fg_tps": fg["decode_tps"], "again_tps": again["decode_tps"]}
    finally:
        e.close()
    log = open(out + ".log").read()
    R["demoted_lines"] = [l for l in log.splitlines() if "demoted" in l]
    R["oom"] = "out of memory" in log.lower() or "illegal memory" in log.lower()
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["result"]), "demoted:", len(R["demoted_lines"]), "oom:", R["oom"])


if __name__ == "__main__":
    main()
