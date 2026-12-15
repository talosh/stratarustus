#!/usr/bin/env python3
"""Q6F-I2: checkpoints at the last two <|im_start|> and a thinned ring (`WM_CKPT_KEEP`).

A client in a tool loop sends one request per step, each prompt the last one plus a new assistant message (with its
reasoning) and a tool result. Then it starts a new turn and drops the reasoning of the whole previous turn: the prompt
diverges at the first assistant message of the turn, dozens of requests back. With two checkpoints the engine could
only rewind to one of the last two, which lie after that point, and read everything again. With the thinned ring it
rewinds to one near the divergence. The restored answer must equal a cold run's (same greedy ids).

usage: ckpt_ring_test.py <out json> [--steps 40] [--doc-tokens 16000] [--think 300] [--exe BIN] [--env K=V ...]
needs MD, TK, GPU_LOCK in the environment (as ckpt_test.py)
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
import proto  # noqa: E402
import tok_ids  # noqa: E402

IM_START, IM_END = 248045, 248046
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--doc-tokens", type=int, default=16000)
    ap.add_argument("--think", type=int, default=300, help="reasoning tokens in each assistant message of the loop")
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--log", default="/dev/null")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    tk = tok_ids.load(os.environ["TK"])
    enc = tk.encode
    nl = enc("\n")

    text = ""
    for dp, _, fs in os.walk(os.path.join(ROOT, "crates")):
        for f in sorted(fs):
            if f.endswith(".rs") and len(text) < a.doc_tokens * 6:
                text += open(os.path.join(dp, f), errors="ignore").read()
    doc = enc(text)[: a.doc_tokens]

    def turn(role, ids):
        return [IM_START] + enc(role) + nl + ids + [IM_END] + nl

    hdr = [IM_START] + enc("assistant") + nl
    head = turn("system", enc("You are a careful assistant.")) + turn("user", doc + enc("\n\nWork through the items one by one."))

    def think(k):
        return enc("<think>\n" + (f"Considering item {k}: compare the value with the earlier ones and decide. " * 40)) [: a.think] + enc("\n</think>\n\n")

    def step_msgs(k, with_think):
        body = enc(f"Item {k}: checked, the value is {k * 7}.")
        return turn("assistant", (think(k) if with_think else []) + body) + turn("user", enc(f"<tool_response>\nitem {k}: ok {k * 13}\n</tool_response>"))

    def prompt_k(k):  # the request that starts step k: steps before it done, thinking kept, ends with the header
        out = list(head)
        for j in range(1, k):
            out += step_msgs(j, True)
        return out + hdr + enc("<think>\n")

    final = list(head)
    for j in range(1, a.steps + 1):
        final += step_msgs(j, False)  # the whole previous turn without its reasoning
    final += turn("user", enc("What value did item 7 report? Answer with just the number.")) + hdr + enc("<think>\n\n</think>\n\n")
    ctx = max(len(final), len(prompt_k(a.steps))) + 4096
    env = dict(kv.split("=", 1) for kv in a.env)
    res = {"steps": a.steps, "doc_tokens": len(doc), "final_tokens": len(final), "max_context": ctx, "env": env}
    with proto.Engine(exe=a.exe, max_context=ctx, log=a.log if a.log != "/dev/null" else "/tmp/ckpt_ring.log", extra_args=["--no-embed"], env=env) as en:
        en.log_tail()
        for k in range(1, a.steps + 1):
            r = en.gen(prompt_k(k), 4)
            assert r["err"] is None, r
        log = en.log_tail()
        res["ckpts_taken"] = sum("checkpoint at" in l for l in log)
        r2 = en.gen(final, a.new, "logprobs=5")
        tail = en.log_tail()
        m = [l for l in tail if "GEN prompt" in l]
        restored_at = int(re.search(r"restore (\d+)", m[-1]).group(1)) if m and "restore" in m[-1] else 16000
        res["final_restored"] = {"ttft_s": r2["ttft_s"], "resume": r2["resume"], "gen_line": m[-1] if m else None, "tokens": r2["tokens"]}
        en.gen(enc("Hello"), 2)  # an unrelated prompt drops the state and its checkpoints
        en.log_tail()
        r3 = en.gen(final, a.new, "logprobs=5")
        res["final_cold"] = {"ttft_s": r3["ttft_s"], "resume": r3["resume"], "tokens": r3["tokens"]}
        # cold runs whose prefill is split elsewhere: how far a different chunk alignment alone moves the logprobs
        cold_split = {}
        for m in (12345, restored_at):
            en.gen(enc("Hello"), 2)
            en.gen(final[:m], 0)
            cold_split[m] = en.gen(final, a.new, "logprobs=5")
        en.log_tail()
    same = r2["tokens"] == r3["tokens"] and len(r2["tokens"]) > 0

    def lp(line):  # "LP <lp> id:lp ..." -> (logprob of the emitted token, {id: lp})
        w = line.split()
        return float(w[1]), {int(x.split(":")[0]): float(x.split(":")[1]) for x in w[2:]}

    def dist(x, y):  # max |difference| of the emitted token's logprob, and of the top-5 entries, over the first 8 tokens
        e = [abs(lp(p)[0] - lp(q)[0]) for p, q in zip(x["lps"], y["lps"])][:8]
        t5 = [max((abs(lp(p)[1][k] - lp(q)[1][k]) for k in lp(p)[1].keys() & lp(q)[1].keys()), default=0) for p, q in zip(x["lps"], y["lps"])][:8]
        return {"emitted": round(max(e), 4), "top5": round(max(t5), 4)}

    cs = list(cold_split.values())
    res["diff_restored_vs_cold"] = dist(r2, r3)
    res["diff_cold_split_vs_cold"] = {str(m): dist(r, r3) for m, r in cold_split.items()}
    res["diff_restored_vs_cold_split_same_point"] = dist(r2, cold_split[restored_at])
    res["same_tokens_in_all"] = all(r["tokens"] == r3["tokens"] for r in cs)
    res["identical"] = same
    json.dump(res, open(a.out, "w"), indent=1)
    gl = res["final_restored"]["gen_line"] or ""
    mm = re.search(r"common (\d+) -> (.*)$", gl)
    print(f"{a.steps} steps, final {len(final)} tokens; {res['ckpts_taken']} checkpoints taken; restored: {mm.group(2) if mm else '?'} (common {mm.group(1) if mm else '?'}) "
          f"ttft {r2['ttft_s']:.2f} s (resume {r2['resume']}); cold ttft {r3['ttft_s']:.2f} s; identical={same}; env={env}\n"
          f"logprob diffs: restored/cold {res['diff_restored_vs_cold']}; cold split at {restored_at}/cold {res['diff_cold_split_vs_cold'][str(restored_at)]}; "
          f"cold split 12345/cold {res['diff_cold_split_vs_cold']['12345']}; restored/cold split same point {res['diff_restored_vs_cold_split_same_point']}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
