#!/usr/bin/env python3
"""Q6F-API: real-world agent tests through the OpenAI-compatible API (tools/serve.sh: upstream server.py + strata-wm).

usage: tools/serve.sh run python3 bench/serve/agent_test.py --out <dir> [--tasks all|t1,t2] [--sampled]

A small agent loop (chat completions with tools, thinking on by default) over a READ-ONLY view of this repository
(git-tracked files under crates/, docs/, bench/, tools/, config/): list_dir, grep, read_file. Each task's expected
answer is computed from the repository at run time. Recorded per task: steps, tool calls (and whether every call's
arguments parsed as JSON and named a real tool), answer correctness, per-request wall time, prompt and cached tokens
(engine state reuse across the turns), finish reasons, errors. Exit 0 when every task passes.
Stdlib only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCOPE = ("crates/", "docs/", "bench/", "tools/", "config/")


def tracked():
    out = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    return sorted(f for f in out if f.startswith(SCOPE) and not f.endswith((".tokens", ".bin")))


FILES = tracked()


def safe(path):
    p = os.path.normpath(path.strip().lstrip("./"))
    return p if (p in FILES or any(f.startswith(p.rstrip("/") + "/") for f in FILES)) else None


def t_list_dir(path=""):
    p = (os.path.normpath(path.strip().lstrip("./")) + "/") if path.strip() not in ("", ".", "/") else ""
    ents = sorted({f[len(p):].split("/")[0] + ("/" if "/" in f[len(p):] else "") for f in FILES if f.startswith(p)})
    return "\n".join(ents[:200]) if ents else f"no such directory: {path}"


def t_grep(pattern, path=""):
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return f"bad regex: {e}"
    p = os.path.normpath(path.strip().lstrip("./")) if path.strip() not in ("", ".", "/") else ""
    hits = []
    for f in FILES:
        if p and not (f == p or f.startswith(p.rstrip("/") + "/")):
            continue
        try:
            for i, line in enumerate(open(os.path.join(ROOT, f), errors="replace"), 1):
                if rx.search(line):
                    hits.append(f"{f}:{i}: {line.rstrip()[:200]}")
                    if len(hits) >= 60:
                        return "\n".join(hits) + "\n(truncated at 60 matches)"
        except (IsADirectoryError, FileNotFoundError):
            pass
    return "\n".join(hits) or "no matches"


def t_read_file(path, start=1, end=None):
    p = safe(path)
    if not p or p not in FILES:
        return f"no such file: {path}"
    lines = open(os.path.join(ROOT, p), errors="replace").read().splitlines()
    start = max(1, int(start or 1))
    end = min(len(lines), int(end) if end else start + 399, start + 3999)
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1)) + (f"\n({len(lines)} lines in file)")


TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List a directory of the repository",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search repository files for a Python regex; returns file:line: text",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"},
                                                                                      "path": {"type": "string", "description": "file or directory (optional)"}},
                                                     "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read lines of a file (1-based, inclusive; up to 4000 lines)",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                                                      "end": {"type": "integer"}}, "required": ["path"]}}},
]
IMPL = {"list_dir": t_list_dir, "grep": t_grep, "read_file": t_read_file}


def src(path):
    return open(os.path.join(ROOT, path)).read()


def expected():
    """Task id -> (question, list of accepted answer patterns), computed from the repository now."""
    tp = src("crates/wm-engine/src/tp.rs")
    grow = re.search(r'WM_KV_GROW"\).*?unwrap_or\((\d+)', tp, re.S).group(1)
    # C10 wrote `(upto + N)` inline; since Q6F-Q2 the body is `kv_rows_h(upto, cap, N)`
    m = re.search(r"fn kv_rows_min\b.*?(?:\(upto \+ (\d+)\)|kv_rows_h\(upto, cap, (\d+)\))", tp, re.S)
    minimal = m.group(1) or m.group(2)
    serve_sh = src("tools/serve.sh")
    eport = re.search(r"^EMBED_PORT=(\d+)", serve_sh, re.M).group(1)
    pre = src("crates/wm-cuda/kernels/prefill.cu")
    mb, nbt, ks = re.search(r"constexpr int MB = (\d+), NBT = (\d+), KS = (\d+);", pre).groups()
    serve_rs = src("crates/strata-wm/src/serve.rs")
    im_start = re.search(r"const IM_START: u32 = (\d+)", serve_rs).group(1)
    return {
        "kvgrow": ("In this repository, what is the default number of headroom positions the engine adds when it sizes "
                   "promoted resident KV (the WM_KV_GROW default)? Answer with the number.", [grow]),
        "kvmin": ("Which function computes the minimal KV headroom when the preferred one does not fit, which file is it in, "
                  "and how many positions does it add?", ["kv_rows_min", minimal]),
        "embedport": ("On which port does the staging API's in-process embedding service listen by default (tools/serve.sh)?", [eport]),
        "mmqtile": ("What CTA tile does the dense prefill GEMM kernel mmq_q8p_k use: rows per CTA, tokens per CTA and K step? "
                    "Give the three numbers.", [mb, nbt, ks]),
        "imstart": ("What token id does strata-wm's serve loop use for <|im_start|>?", [im_start]),
        # long context: the whole of three source files go through read_file before the question can be answered
        "longread": ("Read the complete files crates/wm-engine/src/tp/prefill.rs, crates/wm-engine/src/tp.rs and "
                     "crates/strata-wm/src/serve.rs (all lines, using read_file with large ranges), then tell me which "
                     "function in tp.rs sizes resident KV rows to the occupancy plus headroom, and the value of IM_START "
                     "in serve.rs.", ["kv_rows_for", im_start]),
    }


def post(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.monotonic() - t0


def run_task(base, tid, q, pats, args):
    msgs = [{"role": "system", "content": "You are a careful software engineer. Use the tools to look at the repository "
                                          "before answering; answer concisely."},
            {"role": "user", "content": q}]
    rec = {"task": tid, "steps": [], "tool_calls": 0, "bad_calls": 0, "pass": False, "answer": None, "error": None}
    for step in range(args.max_steps):
        body = {"messages": msgs, "tools": TOOLS, "max_tokens": args.max_tokens}
        if args.sampled:
            body.update(temperature=0.7, top_p=0.95, seed=1234 + step)
        else:
            body.update(temperature=0)
        if args.effort:
            body["reasoning_effort"] = args.effort
        s, r, dt = post(base, body)
        u = r.get("usage") or {}
        ch = (r.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        rec["steps"].append({"status": s, "wall_s": round(dt, 2), "finish": ch.get("finish_reason"),
                             "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                             "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")})
        if s != 200:
            rec["error"] = f"HTTP {s}: {json.dumps(r)[:300]}"
            return rec
        calls = m.get("tool_calls") or []
        if not calls:
            ans = m.get("content") or ""
            rec["answer"] = ans[-600:]
            rec["pass"] = all(re.search(r"(?<![\w])" + re.escape(p) + r"(?![\w])", ans) for p in pats)
            return rec
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        for c in calls:
            rec["tool_calls"] += 1
            fn = (c.get("function") or {}).get("name")
            try:
                a = json.loads((c.get("function") or {}).get("arguments") or "{}")
                ok = fn in IMPL and isinstance(a, dict)
            except ValueError:
                a, ok = {}, False
            if not ok:
                rec["bad_calls"] += 1
                out = f"error: bad tool call {fn!r}"
            else:
                try:
                    out = IMPL[fn](**a)
                except TypeError as e:
                    rec["bad_calls"] += 1
                    out = f"error: {e}"
            msgs.append({"role": "tool", "tool_call_id": c.get("id", "call_0"), "content": out})
    rec["error"] = f"no answer after {args.max_steps} steps"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SERVE_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--effort", default="", help="reasoning_effort (default: the server's; 'none' = thinking off)")
    ap.add_argument("--sampled", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ex = expected()
    tids = list(ex) if a.tasks == "all" else a.tasks.split(",")
    recs = []
    for tid in tids:
        q, pats = ex[tid]
        t0 = time.monotonic()
        r = run_task(a.url.rstrip("/"), tid, q, pats, a)
        r["wall_s"] = round(time.monotonic() - t0, 1)
        r["max_prompt_tokens"] = max((s.get("prompt_tokens") or 0) for s in r["steps"]) if r["steps"] else 0
        recs.append(r)
        print(f"{'PASS' if r['pass'] else 'FAIL'} {tid}: {len(r['steps'])} steps, {r['tool_calls']} calls ({r['bad_calls']} bad), "
              f"{r['wall_s']} s, max prompt {r['max_prompt_tokens']}  {r['error'] or ''}", flush=True)
    summ = {"url": a.url, "sampled": a.sampled, "effort": a.effort or "server default", "tasks": recs,
            "all_pass": all(r["pass"] for r in recs), "bad_calls": sum(r["bad_calls"] for r in recs)}
    name = "agent-sampled.json" if a.sampled else "agent-greedy.json"
    json.dump(summ, open(os.path.join(a.out, name), "w"), indent=1)
    print("all_pass", summ["all_pass"])
    sys.exit(0 if summ["all_pass"] else 1)


if __name__ == "__main__":
    main()
