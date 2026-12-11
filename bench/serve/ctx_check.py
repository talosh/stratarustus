#!/usr/bin/env python3
"""Long-context check through the API: needles at three depths of a source-code haystack that fills the served
context, one question for all three, a second turn that must resume the engine state, and a sampled long answer.

usage: ctx_check.py --terminal <upstream terminal dir> --tokenizer <pack tokenizer dir> [--url U] [--fill 0.97] [--out F]
$STRATA_API_KEY, when set, is sent as the Bearer key. Needs the server venv (regex). Exit 0 when every check passes."""
import argparse, json, os, random, sys, time, urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terminal", required=True, help="haystack source and strata_tokenizer.py")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--fill", type=float, default=0.97)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    a = ap.parse_args()
    key = os.environ.get("STRATA_API_KEY", "")
    head = {"content-type": "application/json", **({"authorization": "Bearer " + key} if key else {})}

    def call(path, body=None):
        req = urllib.request.Request(a.url + path, json.dumps(body).encode() if body else None, head)
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read())

    sys.path.insert(0, str(Path(a.terminal) / "tools"))
    import strata_tokenizer as ST
    t = Path(a.tokenizer)
    vocab = json.loads((t / "vocab.json").read_text())
    toks = [None] * len(vocab)
    for k, i in vocab.items():
        toks[i] = k
    cfg = json.loads((t / "tokenizer.json").read_text())
    tk = ST.Tokenizer(toks, (t / "merges.txt").read_text().split("\n"), json.loads((t / "token_type.json").read_text()),
                      cfg["pre"], cfg["special_ids"])

    ctx = call("/health")["max_context"]
    budget = int(ctx * a.fill)
    rng = random.Random(a.seed)
    needles = [(d, v, rng.randrange(10000, 99999)) for d, v in ((0.03, "amber"), (0.5, "cobalt"), (0.96, "ember"))]
    parts, n, placed = [], 0, 0
    src = Path(a.terminal)
    for f in sorted(p for p in src.rglob("*") if p.suffix in {".py", ".md", ".rs"} and p.is_file()):
        if n >= budget:
            break
        text = f"# file: {f.relative_to(src)}\n{f.read_text(errors='replace')}\n"
        m = len(tk.encode(text))
        if n + m > budget:
            text = text[: int(len(text) * (budget - n) / m * 0.95)]
            m = len(tk.encode(text))
        while placed < 3 and n + m >= needles[placed][0] * budget:
            _, v, num = needles[placed]
            cut = max(0, int((needles[placed][0] * budget - n) / max(m, 1) * len(text)))
            cut = text.rfind("\n", 0, cut) + 1
            text = text[:cut] + f"\nNote: the access code for vault {v} is {num}.\n" + text[cut:]
            placed += 1
        parts.append(text)
        n += m
        if n >= budget - 200:
            break
    ask = ("\n\nIgnore the code above except for the three vault notes. List the access codes for vaults amber, "
           "cobalt and ember, in that order, as three numbers.")
    results = {"max_context": ctx, "checks": []}

    def check(name, ok, **kw):
        results["checks"].append({"check": name, "ok": bool(ok), **kw})
        print(("ok   " if ok else "FAIL ") + name, kw, flush=True)

    def chat(messages, **kw):
        t0 = time.monotonic()
        r = call("/v1/chat/completions", {"messages": messages, **kw})
        u = r["usage"]
        return r["choices"][0], u, {"wall_s": round(time.monotonic() - t0, 1), "prompt": u["prompt_tokens"],
                                    "out": u["completion_tokens"],
                                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                    "timings": r.get("timings")}

    m = [{"role": "user", "content": "".join(parts) + ask}]
    greedy = {"temperature": 0, "reasoning_effort": "none"}
    c, u, info = chat(m, max_tokens=80, **greedy)
    ans = c["message"]["content"]
    check("three needles", all(str(x[2]) in ans for x in needles), expected=[x[2] for x in needles], answer=ans[:160], **info)
    m += [c["message"], {"role": "user", "content": "Now only the cobalt code."}]
    c, u, info = chat(m, max_tokens=40, **greedy)
    check("second turn resumes", str(needles[1][2]) in c["message"]["content"] and info["cached"] > 0.9 * info["prompt"],
          answer=c["message"]["content"][:80], **info)
    room = ctx - info["prompt"] - 200
    m += [c["message"], {"role": "user", "content": "Write a Python LRU cache class with type hints, then explain it."}]
    c, u, info = chat(m, max_tokens=min(1200, room), temperature=1.0, top_p=0.95, top_k=20, seed=1,
                      reasoning_effort="none")
    text = c["message"]["content"]
    check("sampled long answer past the full prompt", "class " in text and "def " in text, finish=c["finish_reason"],
          head=text[:80], **info)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))
    sys.exit(0 if all(x["ok"] for x in results["checks"]) else 1)


main()
