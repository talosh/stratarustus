#!/usr/bin/env python3
"""SC144-8: the anchor checkpoint (end of the system block) survives an adoption (short check, real model).

usage: adopt_anchor_test.py <strata-wm> <trunk.gguf> <ple.gguf> <out.json> [--ctx N]

Token-level chat structure (<|im_start|> role \\n body), a 2.5K-token system block S, greedy:
  1. GEN A  = S + user + assistant + user + header           (fresh; checkpoints at the anchor and the turns)
  2. JOB    prefill of A' = S + memory + user (the compacted form), then GEN A' + header adopts that session
  3. GEN Bc = S + another user turn + header                   (another conversation with the same system block)
Step 3 restores the anchor (RESUME at the end of S) when the adoption kept it; it reads from scratch (RESUME 0) when
it did not. Run twice: as built, and with WM_CKPT_KEEP_ADOPT=0 (the control). Fixtures as bg_test.py ($FX).
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402

IM, NL, SYS, USER, ASSIST = 248045, 198, 100, 200, 300


def turn(role, body):
    return [IM, role, NL] + body


def run(exe, trunk, ple, ctx, log, extra):
    src = bt.tokens(f"{bt.FX}/src/src-8k.tokens")
    mix = bt.tokens(f"{bt.FX}/mix-8k.tokens")
    S = turn(SYS, src[:2500])
    head = [IM, ASSIST, NL]
    A = S + turn(USER, mix[:1500]) + turn(ASSIST, mix[1500:1700]) + turn(USER, mix[1700:2500]) + head
    A2 = S + turn(USER, src[3000:3600]) + turn(USER, mix[1700:2500])
    Bc = S + turn(USER, mix[3000:4000]) + head
    env = dict(os.environ, _LOG=log, **extra)
    e = bt.Eng(exe, trunk, ple, ctx, env)
    try:
        a = e.gen(A, 16)
        jr = e.job("JOB a1 prefill " + ",".join(map(str, A2)))
        g = e.gen(A2 + head, 16)
        b = e.gen(Bc, 16)
    finally:
        e.close()
    lines = [l for l in open(log).read().splitlines() if "GEN prompt" in l or "adoption keeps" in l or "adopted session" in l]
    return {"anchor": len(S) + 1, "job": jr[-1], "a_resume": a["resume"], "adopt_resume": g["resume"], "b_resume": b["resume"],
            "b_ids": b["ids"], "lines": lines}


def main():
    exe, trunk, ple, out = sys.argv[1:5]
    ctx = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 147456
    R = {"kept": run(exe, trunk, ple, ctx, out + ".kept.log", {}),
         "control": run(exe, trunk, ple, ctx, out + ".control.log", {"WM_CKPT_KEEP_ADOPT": "0"})}
    k, c = R["kept"], R["control"]
    R["verdict"] = {"anchor": k["anchor"], "b_resume_kept": k["b_resume"], "b_resume_control": c["b_resume"],
                    "restored_with_keep": k["b_resume"] > 0, "fresh_in_control": c["b_resume"] == 0,
                    "same_ids": k["b_ids"] == c["b_ids"]}
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["verdict"]))
    for l in k["lines"]:
        print("kept:", l)
    for l in c["lines"]:
        print("control:", l)


if __name__ == "__main__":
    main()
