#!/usr/bin/env python3
"""SC144-11: two parked conversations (main and side) and the reserve kept after a generation job (short check).

usage: park2_test.py <strata-wm> <trunk.gguf> <ple.gguf> <out.json> [--ctx N]

Token-level chat structure, greedy, conversations of ~10K tokens with different system blocks:
  GEN A (fresh), GEN B (A parked), GEN A' = A + reply + user turn (A comes back, B parked in turn),
  GEN B' (B comes back). Then a generation job and a GEN: the reserve stays after the job (SC144-11 hold).
Run as built and with WM_PARK=0 (the control: every switch reads from scratch); A' and B' ids are compared.
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402

IM, NL, SYS, USER, ASSIST = 248045, 198, 100, 200, 300


def turn(role, body):
    return [IM, role, NL] + body


def run(exe, trunk, ple, ctx, log, extra):
    big = bt.tokens(f"{bt.FX}/mix-32k.tokens")
    src = bt.tokens(f"{bt.FX}/src/src-8k.tokens")
    head = [IM, ASSIST, NL]
    A = turn(SYS, src[:2500]) + turn(USER, big[:6000]) + turn(ASSIST, big[6000:6200]) + turn(USER, src[2500:3500]) + head
    B = turn(SYS, src[4000:6500]) + turn(USER, big[10000:16000]) + head
    e = bt.Eng(exe, trunk, ple, ctx, dict(os.environ, _LOG=log, **extra))
    try:
        a = e.gen(A, 16)
        b = e.gen(B, 16)
        A2 = A + a["ids"] + [248046, NL] + turn(USER, src[3500:3800]) + head
        a2 = e.gen(A2, 16)
        B2 = B + b["ids"] + [248046, NL] + turn(USER, src[6500:6800]) + head
        b2 = e.gen(B2, 16)
        jr = e.job("JOB g1 gen 8 " + ",".join(map(str, turn(USER, src[7000:7400]) + head)))
        c = e.gen(B2 + b2["ids"] + [248046, NL] + turn(USER, src[6800:6900]) + head, 8)
    finally:
        e.close()
    lines = [l for l in open(log).read().splitlines() if any(k in l for k in ("GEN prompt", "parked", "adopted", "reserve"))]
    return {"resume": [x["resume"] for x in (a, b, a2, b2, c)], "a2_ids": a2["ids"], "b2_ids": b2["ids"], "job": jr[-1], "lines": lines,
            "lens": [len(A), len(B), len(A2), len(B2)]}


def main():
    exe, trunk, ple, out = sys.argv[1:5]
    ctx = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 147456
    R = {"park": run(exe, trunk, ple, ctx, out + ".park.log", {}),
         "control": run(exe, trunk, ple, ctx, out + ".control.log", {"WM_PARK": "0"})}
    p, c = R["park"], R["control"]
    lg = "\n".join(p["lines"])
    after_job = lg.split("job g1")[-1] if "job g1" in lg else ""
    R["verdict"] = {"resume_park": p["resume"], "resume_control": c["resume"], "lens": p["lens"],
                    "same_ids": p["a2_ids"] == c["a2_ids"] and p["b2_ids"] == c["b2_ids"],
                    "side_parked_on_return": "conversation left for a parked one parked" in lg,
                    "reserve_held_after_gen_job": "reserve 0 MiB" not in after_job}
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["verdict"]))
    for l in p["lines"]:
        print("park:", l[:200])


if __name__ == "__main__":
    main()
