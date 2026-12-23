#!/usr/bin/env python3
"""G4: does the Rust request side of seamless (records, expand, view, header) equal the Python module's?

Scenarios are built from the shapes the module writes (records with key / k / strip_to / replacement / created ...), over long
OpenAI-format tool loops, and cover whole histories, edited histories, the newest-record rule, thought stripping, and the `strata_base`
protocol (tails, unknown / wrong / malformed bases, a base with no records). Python = production's frontend + our seamless.py with a
stand-in service (mode off, no worker); Rust = `strata-api --seam`. Needs no GPU.
"""
import argparse, copy, json, os, random, subprocess, sys, tempfile, types

ap = argparse.ArgumentParser()
ap.add_argument("--terminal", required=True)
ap.add_argument("--seamless", required=True)
ap.add_argument("--rust", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.environ["STRATA_SEAMLESS"] = "off"
os.environ["STRATA_SEAMLESS_DIR"] = tempfile.mkdtemp(prefix="seamcheck-")
os.environ["STRATA_SEAMLESS_HASH_KEEP"] = "0"
sys.path.insert(0, a.terminal); sys.path.insert(0, a.terminal + "/serve"); sys.path.insert(0, a.seamless)   # ours first: production has no expand / BaseLost
import seamless as sc  # noqa: E402
from frontend import openai_to_messages, use_family  # noqa: E402
use_family("qwen4")

rng = random.Random(3)
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron".split()
para = lambda n: " ".join(rng.choice(words) for _ in range(n))


def conversation(n_steps):
    ms = [{"role": "system", "content": "You are careful. " + para(20)}, {"role": "user", "content": "Start. " + para(10)}]
    for i in range(n_steps):
        ms.append({"role": "assistant", "content": para(6), "reasoning_content": para(8),
                   "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "sh", "arguments": json.dumps({"cmd": para(3)})}}]})
        ms.append({"role": "tool", "tool_call_id": f"c{i}", "content": para(30)})
        if i % 4 == 3:
            ms.append({"role": "assistant", "content": para(5), "reasoning_content": para(4)})
            ms.append({"role": "user", "content": para(12)})
    return ms


raw = conversation(60)
norm = openai_to_messages({"messages": raw})[0]
assert len(norm) == len(raw)
users = [i for i, m in enumerate(norm) if m["role"] == "user" and i > 1]
k1, k2, k3, kb = users[2], users[8], users[5], users[6]
chain = sc.prefix_hashes(norm)
mem = lambda t: [{"role": "system", "content": norm[0]["content"]}, {"role": "user", "content": sc.MEMORY_INTRO + t}]
rec = lambda k, **kw: {"key": chain[k - 1], "k": k, "strip_to": 0, "replacement": mem(f"memory at {k}"), "created": 1.0e9 + k, "n": k, "memory_tokens": 100, "shadow_tokens": 200, **kw}
r1, r2, r3 = rec(k1), rec(k2, strip_to=min(len(raw), k2 + 20)), rec(k3)
decoy = {**rec(kb), "key": "0" * 64}
records = [r1, r2, r3, decoy]
base = lambda r: {"key": r["key"], "k": r["k"]}
tail = lambda k: raw[k:]


def req(messages, **kw): return {"model": "x", "messages": messages, **kw}
edited = copy.deepcopy(raw); edited[10]["content"] = "edited early"
edited_late = copy.deepcopy(raw); edited_late[k2 + 3]["content"] = "edited after the cut"
cases = {
    "whole": req(raw),
    "whole-newer-turns": req(raw + [{"role": "user", "content": "one more"}]),
    "whole-short-older-record": req(raw[:k2 - 1]),
    "whole-before-any-record": req(raw[:k1 - 1]),
    "edited-early": req(edited),
    "edited-after-cut": req(edited_late),
    "tail-newest-base": req(tail(k2), strata_base=base(r2)),
    "tail-older-base": req(tail(k1), strata_base=base(r1)),
    "tail-base-with-newer-turns": req(tail(k2) + [{"role": "user", "content": "more"}], strata_base=base(r2)),
    "tail-unknown-key": req(tail(k2), strata_base={"key": "f" * 64, "k": k2}),
    "tail-wrong-k": req(tail(k2), strata_base={"key": r2["key"], "k": k2 + 1}),
    "tail-decoy": req(tail(kb), strata_base=base(decoy)),
    "base-short-key": req(tail(k2), strata_base={"key": "abc", "k": k2}),
    "base-k-string": req(tail(k2), strata_base={"key": r2["key"], "k": str(k2)}),
    "base-k-zero": req(tail(k2), strata_base={"key": r2["key"], "k": 0}),
    "base-k-bool": req(tail(k2), strata_base={"key": r2["key"], "k": True}),
    "base-k-float": req(tail(k2), strata_base={"key": r2["key"], "k": float(k2)}),
    "base-not-object": req(tail(k2), strata_base="x"),
    "base-null": req(raw, strata_base=None),
    "base-edited-tail": req(edited_late[k2:], strata_base=base(r2)),
}


def py_run(records_, cases_):
    svc = types.SimpleNamespace(engine=types.SimpleNamespace(max_context=147456, proc=None), tok=None)
    seam = sc.Seamless(svc)
    seam.records = copy.deepcopy(records_)
    out = []
    for c in cases_.values():
        try:
            messages = openai_to_messages(c)[0]
            orig = seam.expand(c, messages)
            v = seam.view(orig)
            out.append({"view": v, "replaced": seam.local.replaced, "base_key": seam.local.base_key, "header": seam.header(orig, v, 1234)})
        except sc.BaseLost:
            out.append({"error": "BaseLost"})
        except ValueError as e:
            out.append({"error": f"ValueError {e}"})
    return out


def rust_run(records_, cases_):
    scenario = {"records": records_, "cases": [{"request": c} for c in cases_.values()]}
    p = subprocess.run([a.rust, "--seam"], input=json.dumps(scenario), capture_output=True, text=True)
    if p.returncode:
        print(p.stderr[-600:]); sys.exit(2)
    return json.loads(p.stdout)


norm_json = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False)
bad, rows = 0, []
for label, recs in (("records", records), ("no-records", [])):
    py, rs = py_run(recs, cases), rust_run(recs, cases)
    for (name, _), p, r in zip(cases.items(), py, rs):
        if "error" in p or "error" in r:
            ok = p.get("error", "").startswith("BaseLost") == (r.get("error") == "BaseLost") and ("error" in p) == ("error" in r)
            note = "" if ok else f"python {p.get('error', 'ok')} / rust {r.get('error', 'ok')}"
        else:
            ok = norm_json(p["view"]) == norm_json(r["view"]) and p["replaced"] == r["replaced"] and p["base_key"] == r["base_key"] and p["header"] == r["header"]
            note = "" if ok else f"replaced {p['replaced']}/{r['replaced']} header {p['header']!r}/{r['header']!r} view len {len(p['view'])}/{len(r['view'])}"
            if not ok and len(p["view"]) == len(r["view"]):
                i = next((i for i, (x, y) in enumerate(zip(p["view"], r["view"])) if norm_json(x) != norm_json(y)), None)
                note += f" first diff {i}"
        bad += not ok
        rows.append({"records": label, "case": name, "same": ok, "note": note, "replaced": p.get("replaced"), "error": p.get("error")})
        print(("ok   " if ok else "DIFF ") + f"{label:10s} {name:28s} {('replaced=' + str(p['replaced'])) if 'replaced' in p else p.get('error')} {note}")
json.dump({"cases": len(rows), "different": bad, "results": rows}, open(a.out, "w"), indent=1)
print(f"\n{len(rows) - bad}/{len(rows)} equal")
sys.exit(1 if bad else 0)
