#!/usr/bin/env python3
"""G4 groundwork: does the Rust normalisation + hash chain equal the Python server's, message by message?

For every request of the corpus: Python = production's `frontend.openai_to_messages` (family qwen4) and our `seamless.prefix_hashes`
(cache off; the `--seamless` directory is searched last, so with production's terminal dir first the reference is production's own plain `prefix_hashes`); Rust = `strata-api --chain`. Compared: the normalised messages (as sorted JSON), the chain, and whether the request is
refused. Needs no GPU and no server.

    rust_chain_check.py --terminal /nvme/stratarustus-prod/terminal --seamless tools/seamless/server \
        --rust crates/strata-api/target/release/strata-api --out result.json
"""
import argparse, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--terminal", required=True)
ap.add_argument("--seamless", required=True, help="directory with seamless.py (the version with prefix_hashes / _chain)")
ap.add_argument("--rust", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--long-tokens", type=int, default=60000)
ap.add_argument("--extra", nargs="*", default=[], help="files with one request (JSON) per line")
a = ap.parse_args()
os.environ["STRATA_SEAMLESS_HASH_KEEP"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.terminal)
sys.path.insert(0, a.terminal + "/serve")
sys.path.insert(0, a.seamless)
import corpus_requests, seamless as sc  # noqa: E402
from frontend import openai_to_messages, use_family  # noqa: E402
use_family("qwen4")

C = corpus_requests.build(a.long_tokens)
for path in a.extra:
    for j, line in enumerate(open(path)):
        if line.strip():
            C.append({"name": f"{os.path.basename(path)}#{j}", "req": json.loads(line)})

py = []
for c in C:
    try:
        # the effort words and template kwargs are validated in the same function but do not touch the messages: left to rust_corpus_check.py
        req = {k: v for k, v in c["req"].items() if k not in ("reasoning_effort", "reasoning", "chat_template_kwargs")}
        msgs = openai_to_messages(req)[0]
        py.append({"messages": msgs, "chain": sc.prefix_hashes(msgs)})
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        py.append({"error": f"{type(e).__name__}: {e}"})

proc = subprocess.run([a.rust, "--chain"], input="\n".join(json.dumps(c["req"]) for c in C) + "\n", capture_output=True, text=True)
rs = [json.loads(l) for l in proc.stdout.splitlines()]
if len(rs) != len(C):
    print("rust answered", len(rs), "of", len(C), proc.stderr[-400:]); sys.exit(2)

norm = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False)
bad, rows = 0, []
for c, p, r in zip(C, py, rs):
    if "error" in p or "error" in r:
        ok = ("error" in p) == ("error" in r)
        note = "" if ok else (f"python {'refused: ' + p['error'] if 'error' in p else 'accepted'}; rust {'refused: ' + r['error'] if 'error' in r else 'accepted'}")
    else:
        same_m = [norm(x) for x in p["messages"]] == [norm(x) for x in r["messages"]]
        same_c = p["chain"] == r["chain"]
        ok, note = same_m and same_c, ""
        if not ok:
            first = next((i for i, (x, y) in enumerate(zip(p["messages"], r["messages"])) if norm(x) != norm(y)), None)
            note = f"messages differ at {first}: python {norm(p['messages'][first])[:160]} | rust {norm(r['messages'][first])[:160]}" if first is not None else (
                f"message counts {len(p['messages'])}/{len(r['messages'])}" if len(p["messages"]) != len(r["messages"]) else "chain differs")
    bad += not ok
    rows.append({"name": c["name"], "same": ok, "note": note, "messages": len(p.get("messages", [])), "rust_chain_ms": r.get("chain_ms")})
    if not ok or c["name"].startswith("long"):
        print(("ok   " if ok else "DIFF ") + f"{c['name']:36s} {note}" + (f" ({len(p.get('messages', []))} msgs, rust chain {r.get('chain_ms', 0):.1f} ms)" if ok else ""))
json.dump({"requests": len(C), "different": bad, "results": rows}, open(a.out, "w"), indent=1)
print(f"\n{len(C) - bad}/{len(C)} equal")
sys.exit(1 if bad else 0)
