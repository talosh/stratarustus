#!/usr/bin/env python3
"""SC-5: continuous-inference benchmark for seamless compaction (docs/SEAMLESS_COMPACTION.md, brief section 20).

usage: seamless_e2e.py <strata-wm> <trunk.gguf> <ple.gguf> <out-dir> [--modes none,sync,async] [--turns 26]
                       [--ctx 65536] [--idle 0.5]

One engine process; for each mode a fresh session runs the same conversation: a system prompt (protected), facts
with exact values in the first turns, then large "tool outputs" (real text from the fixtures) the assistant
comments on, then a quiz on the early facts. Modes:
  none   no compaction (the conversation is sized to fit the context, so this is the quality and speed baseline)
  sync   compaction in the foreground when the threshold is reached (the memory written, the new view re-read)
  async  background compaction: memory job, shadow build, catch-up, commit at a turn boundary
Measured per turn: decode speed, inter-token gaps, time to first token, the mode at the turn's start; per
compaction: region and memory sizes, durations, catch-ups; per mode: wall time, quiz score, tokens per hour.
"""
import json, os, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "seamless"))
import seamless as S  # noqa: E402

FX = os.environ.get("FX", "/nvme/stratarustus-data/ctx")
SYSTEM = ("You are a careful engineering assistant working with the user on a long project. Answer in at most three "
          "short sentences. Use British spelling. When asked for a value, give it exactly as it was stated.")
FACTS = [
    ("The build cache for this project lives at /nvme/cache/ab12-7731. Please remember that path.", "build cache path", "/nvme/cache/ab12-7731"),
    ("Our latency target for the voice loop is 37.5 ms per frame; anything above that is a regression.", "latency target for the voice loop", "37.5"),
    ("We rejected the 'ring-merge' approach because it doubled the VRAM use. Do not suggest it again.", "approach we rejected, and why", "ring-merge"),
    ("The release is tagged v4.18.2-quartz and the owner is Mrs Oduya.", "release tag", "v4.18.2-quartz"),
    ("The calibration run used seed 90210 and 4,096 samples.", "seed of the calibration run", "90210"),
    ("Pending: we still need to re-run the KL check on card 1 before Friday.", "check that is still pending, and on which card", "card 1"),
]


def pct(v, p):
    v = sorted(x for x in v if x is not None)
    return round(v[min(len(v) - 1, int(p / 100 * len(v)))], 4) if v else None


def filler(tok, k, n=1500):
    """the k-th tool output: real text decoded from the fixtures"""
    src = [int(x) for x in open(f"{FX}/mix-32k.tokens").read().split(",")]
    a = (k * n) % (len(src) - n)
    return tok.decode(src[a:a + n])


PROFILES = {
    # large tool outputs about once a second: growth near the cards' whole prompt rate (the adversarial case)
    "tools": dict(policy=dict(soft=14000, preferred=18000, urgent=30000, retain=6000, memory_tokens=1200), chunk=1500, reply=96),
    # conversation: short turns, longer replies, pauses (speech, tools): the common case for ikuri
    "chat": dict(policy=dict(soft=7000, preferred=9000, urgent=15000, retain=3000, memory_tokens=900), chunk=250, reply=200),
    # the conversation thinks before each reply: chatus's keep_thinking "turn" (thinking dropped once settled) ...
    "think": dict(policy=dict(soft=7000, preferred=9000, urgent=15000, retain=3000, memory_tokens=900, think_turns=True,
                              keep_thinking="turn"), chunk=250, reply=600),
    # ... and "all" (every reply's thinking stays until compaction drops it with the region)
    "think-all": dict(policy=dict(soft=7000, preferred=9000, urgent=15000, retain=3000, memory_tokens=900, think_turns=True,
                                  keep_thinking="all"), chunk=250, reply=600),
}


def run_mode(en, tok, tpl, ids, mode, out, turns, ctx, idle, profile="tools"):
    P = PROFILES[profile]
    pol = S.Policy(max_context=ctx, min_interval_s=20.0, consolidate_every=0, **P["policy"])
    arch = out / "archive"
    name = f"{profile}-{mode}"
    (arch / f"{name}.jsonl").unlink(missing_ok=True)
    s = S.Session(en, tok, tpl, ids, name, pol, arch, mode=mode)
    s.add("system", SYSTEM)
    t0 = time.monotonic()
    for f, _, _ in FACTS:
        s.turn(f, max_new=400 if pol.think_turns else 48)
        s.idle(idle)
    for k in range(turns):
        cmd = ["cat src/engine.rs", "journalctl -u strata", "cargo test --release", "git log -p", "nvidia-smi -q"][k % 5]
        if profile == "tools":
            s.turn(f"Here is the output of `{cmd}` (part {k + 1}):\n```\n{filler(tok, k, P['chunk'])}\n```\nOne sentence: anything notable?", max_new=P["reply"])
        else:
            s.turn(f"Next, about this passage:\n\n{filler(tok, k, P['chunk'])}\n\nWhat do you make of it? A short paragraph.", max_new=P["reply"])
        s.idle(idle)
        print(f"[{name}] turn {len(s.turns)} view {s.turns[-1]['view_tokens']} mode {s.turns[-1]['mode']} "
              f"tps {s.turns[-1]['decode_tps'] and round(s.turns[-1]['decode_tps'])} share {s.share}", flush=True)
    # finish a compaction that is still on its way (async), so the quiz sees the steady state
    deadline = time.monotonic() + 300
    while s.job and s.job.state not in ("COMMITTING",) and time.monotonic() < deadline:
        s.idle(0.5)
    t_work = time.monotonic() - t0
    quiz = []
    for _, q, want in FACTS:
        r = s.turn(f"Quick check from much earlier in our conversation: what was the {q}?", max_new=600 if pol.think_turns else 64)
        quiz.append({"q": q, "want": want, "ok": want.lower() in r["text"].lower(), "answer": r["text"][:300]})
    recall = s.recall("ab12-7731", 1)
    T = s.turns
    def sel(pred):
        return [t for t in T[:len(T) - len(FACTS)] if pred(t)]
    normal = sel(lambda t: t["mode"] == "FULL_SPEED" and not t["committed"])
    busy = sel(lambda t: t["mode"] not in ("FULL_SPEED",))
    commits = [t for t in T if t["committed"]]
    first_commit = min((t["turn"] for t in commits), default=None)
    gaps_all = [g for t in T for g in t["gaps"]]
    gaps_busy = [g for t in busy for g in t["gaps"]]
    rep = {
        "mode": mode, "turns": len(T), "work_wall_s": round(t_work, 1),
        "tokens_made": sum(t["made"] for t in T), "tokens_per_hour": round(3600 * sum(t["made"] for t in T[:len(T) - len(FACTS)]) / t_work),
        "peak_view": max(t["view_tokens"] for t in T), "final_view": T[-1]["view_tokens"],
        "decode_tps": {"normal_p50": pct([t["decode_tps"] for t in normal], 50), "busy_p50": pct([t["decode_tps"] for t in busy], 50),
                       "after_commit_p50": pct([t["decode_tps"] for t in sel(lambda t: first_commit is not None and t["turn"] > first_commit and t["mode"] == "FULL_SPEED")], 50)},
        "ttft_s": {"normal_p50": pct([t["ttft_s"] for t in normal], 50), "busy_p50": pct([t["ttft_s"] for t in busy], 50),
                   "commit_turns": [round(t["ttft_s"], 3) for t in commits]},
        "commit_resume": [(t["resume"], t["prompt"]) for t in commits],
        "gaps_ms": {"all_p50": pct([g * 1e3 for g in gaps_all], 50), "all_p99": pct([g * 1e3 for g in gaps_all], 99),
                    "all_max": round(max(gaps_all) * 1e3, 1) if gaps_all else None,
                    "busy_p99": pct([g * 1e3 for g in gaps_busy], 99), "busy_max": round(max(gaps_busy) * 1e3, 1) if gaps_busy else None},
        "turn_wall_s": {"normal_p50": pct([t["wall_s"] for t in normal], 50), "busy_p50": pct([t["wall_s"] for t in busy], 50),
                        "max": round(max(t["wall_s"] for t in T), 2)},
        "compactions": s.done, "quiz": quiz, "quiz_score": sum(q["ok"] for q in quiz), "quiz_of": len(quiz),
        "recall_ok": bool(recall) and "ab12-7731" in recall[0]["content"],
        "memory": s.memory, "stat": en.stat() if mode != "none" else None,
    }
    rep["profile"] = profile
    rep["reasoning_tokens"] = sum(t.get("reasoning_tokens", 0) for t in T)
    (out / f"{name}.turns.json").write_text(json.dumps([{k: v for k, v in t.items() if k != "gaps"} for t in T], indent=1))
    return rep


def main():
    a = sys.argv[1:]
    exe, trunk, ple, out = a[:4]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    modes = opt("--modes", "none,sync,async").split(",")
    profiles = opt("--profiles", "tools").split(",")
    turns, ctx, idle = int(opt("--turns", 26)), int(opt("--ctx", 65536)), float(opt("--idle", 0.5))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok, tpl, tok_id, tpl_id = S.load_text_side()
    env = dict(os.environ)
    env.setdefault("WM_BG_SESSIONS", "2")
    en = S.Engine([exe, "--serve", "--max-context", str(ctx), trunk, ple], env, str(out / "engine.log"))
    R = {"info": en.info, "env": {k: v for k, v in env.items() if k.startswith("WM_")}, "turns": turns, "ctx": ctx, "idle": idle}
    try:
        for pr in profiles:
            for m in modes:
                R[f"{pr}-{m}"] = run_mode(en, tok, tpl, (tok_id, tpl_id), m, out, turns, ctx,
                                          idle if pr == "tools" else float(opt("--chat-idle", 2.0)), pr)
                (out / "report.json").write_text(json.dumps(R, indent=1))
    finally:
        en.close()
        (out / "report.json").write_text(json.dumps(R, indent=1))
    for m in [f"{pr}-{m}" for pr in profiles for m in modes]:
        r = R.get(m)
        if r:
            print(m, json.dumps({k: r[k] for k in ("work_wall_s", "tokens_per_hour", "peak_view", "final_view", "decode_tps", "ttft_s",
                                                   "commit_resume", "gaps_ms", "turn_wall_s", "quiz_score", "recall_ok")}))
            for c in r["compactions"]:
                print("   ", json.dumps(c))


if __name__ == "__main__":
    main()
