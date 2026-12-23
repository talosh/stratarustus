#!/usr/bin/env python3
"""The oracle for the Rust output parser: what the Python server's OutputParser makes of a model's text.

    /nvme/stratarustus-prod/venv/bin/python bench/serve/parser_oracle.py dump OUT.jsonl [--mutants N] [--seed S]
    /nvme/stratarustus-prod/venv/bin/python bench/serve/parser_oracle.py compare OUT.jsonl RUST.jsonl [--show N]

`dump` reads production's own parser corpus (serve/test_tool_corpus.py: the reporters' examples, the drift shapes of the
1,462-turn corpus, ~100 specimens) and the golden file, adds seeded mutations of every text (cut, duplicated, a tag
broken or moved, closers swapped, text wrapped in thinking), and runs the real `OutputParser` over each the way the
server does for a chat request (recover on, declared_only on, the tools of the request): the answer text, the
reasoning text, the calls (name, arguments) and the counters. One JSON object per line.

`compare` reads what `strata-api --parse` made of the same lines and says which differ, by the kind of difference.
"""
import argparse
import json
import random
import sys
from pathlib import Path

PROD = Path("/nvme/stratarustus-prod/terminal")
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(PROD / "serve"))
from serve.frontend import OutputParser  # noqa: E402
from serve import test_tool_corpus as corpus  # noqa: E402

GOLD = json.loads((PROD / "serve/tool_parser_golden.json").read_text())

PIECES = ["<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>", "</think>", "<think>",
          "\n", "\n\n", ">", "<", "```", "</", "<=", "<invoke name=\"x\">", "</invoke>", "True", "null", "{", "[", "\""]


def run(text, tools, thinking, recover, finish="stop", chunk=0, stream_tools=False):
    p = OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover, declared_only=True)
    events = []
    if chunk:
        for k in range(0, len(text), chunk):
            events += p.feed(text[k:k + chunk])
    else:
        events = p.feed(text)
    events += p.finish(finish)
    content = "".join(e.text for e in events if e.kind == "content")
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    calls = [[e.call.name, e.call.arguments] for e in events if e.kind == "tool_call"]
    out = {"content": content, "reasoning": reasoning, "calls": calls, "unread": p.unread, "notes": len(p.notes)}
    if stream_tools:
        # a call announced to the client (name known) and then cut: what the client holds of it (name, the arguments so far)
        done = {e.call.id for e in events if e.kind == "tool_call"}
        started = {e.call.id: [e.call.name, ""] for e in events if e.kind == "tool_start"}
        for e in events:
            if e.kind == "tool_args" and e.call is not None and e.call.id in started:
                started[e.call.id][1] += e.text
        out["announced"] = [v for k, v in started.items() if k not in done]
    return out


def mutate(text, rng):
    t = text
    for _ in range(rng.choice((1, 1, 2, 3, 4))):
        kind = rng.randrange(10)
        if not t:
            break
        i = rng.randrange(len(t))
        if kind == 0:                                   # cut
            t = t[:i]
        elif kind == 1:                                 # delete a range
            t = t[:i] + t[i + rng.randrange(1, 12):]
        elif kind == 2:                                 # insert a piece
            t = t[:i] + rng.choice(PIECES) + t[i:]
        elif kind == 3:                                 # duplicate a range
            j = min(len(t), i + rng.randrange(1, 40))
            t = t[:j] + t[i:j] + t[j:]
        elif kind == 4:                                 # swap a tag for another
            for a, b in (("</parameter>", "</param>"), ("</function>", ""), ("</tool_call>", ""), ("<function=", "<function ="),
                         ("<parameter=", "<parameter ="), ("True", "true"), ("\n</parameter>", "</parameter>")):
                if a in t and rng.random() < 0.5:
                    t = t.replace(a, b, 1)
                    break
        elif kind == 8:                                 # a second call after the text
            t = t + "\n" + text
        elif kind == 9:                                 # a character class of troublemakers inside
            t = t[:i] + rng.choice(("\u00e9", "\U0001f9ea", "\r\n", "\t", "  ", "`", "```\n", "    ")) + t[i:]
        elif kind == 5:                                 # thinking in front
            t = "thinking about it\n</think>\n\n" + t
        elif kind == 6:                                 # text in front
            t = "Sure, doing that now.\n\n" + t
        else:                                           # text after
            t = t + "\n\nDone."
    return t


def specimens(mutants, seed, wild=False):
    rng = random.Random(seed)
    out = []
    for name, spec in corpus.CORPUS.items():
        out.append((name, spec["text"], spec["tools"], spec["thinking"], spec["recover"] or True, spec["finish"]))
        for m in range(mutants):
            think = rng.random() < 0.5 if wild else spec["thinking"]
            fin = rng.choice(("stop", "stop", "length")) if wild else spec["finish"]
            out.append((f"{name}#m{m}", mutate(spec["text"], rng), spec["tools"], think, True, fin))
    for kind in ("xml", "json"):
        for case in GOLD[kind]:
            out.append((f"golden-{kind}-{case['name']}", case["input"], GOLD["tools"], case.get("thinking", False), True, "stop"))
            for m in range(mutants):
                think = rng.random() < 0.5 if wild else case.get("thinking", False)
                fin = rng.choice(("stop", "stop", "length")) if wild else "stop"
                out.append((f"golden-{kind}-{case['name']}#m{m}", mutate(case["input"], rng), GOLD["tools"], think, True, fin))
    return out


def dump(args):
    n = 0
    with open(args.out, "w") as f:
        for name, text, tools, thinking, recover, finish in specimens(args.mutants, args.seed, args.wild):
            try:
                got = run(text, tools, thinking, recover, finish, args.chunk, args.stream_tools)
            except Exception as error:                  # the oracle failing is a result too: Rust must not claim more
                got = {"error": repr(error)}
            f.write(json.dumps({"name": name, "text": text, "tools": tools, "thinking": thinking, "recover": recover,
                                "finish": finish, "want": got}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} specimens written to {args.out}")


def norm(r):
    out = {"content": r.get("content", ""), "reasoning": r.get("reasoning", ""), "calls": r.get("calls", [])}
    if "announced" in r:
        out["announced"] = r["announced"]
    return out


def compare(args):
    want = [json.loads(l) for l in open(args.oracle)]
    got = [json.loads(l) for l in open(args.rust)]
    assert len(want) == len(got), (len(want), len(got))
    kinds = {}
    shown = 0
    equal = 0
    for w, g in zip(want, got):
        if "error" in w["want"]:
            continue
        a, b = norm(w["want"]), norm(g["got"])
        if a == b:
            equal += 1
            continue
        which = tuple(k for k in ("calls", "content", "reasoning", "announced") if a.get(k) != b.get(k))
        if not which:
            which = ("?",)
        if a["calls"] != b["calls"] and not a["calls"]:
            which = ("extra-call",) + which
        kinds.setdefault(which, []).append(w["name"])
        if shown < args.show:
            shown += 1
            print(f"DIFF {w['name']} {which}\n  text: {w['text'][:240]!r}\n  py:   {json.dumps(a, ensure_ascii=False)[:420]}\n  rust: {json.dumps(b, ensure_ascii=False)[:420]}")
    total = sum(1 for w in want if "error" not in w["want"])
    print(f"\n{equal}/{total} equal")
    for k, v in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(v):5d}  differ in {k}   e.g. {v[0]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out")
    d.add_argument("--mutants", type=int, default=20)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--chunk", type=int, default=0, help="feed the parser this many characters at a time (the server feeds tokens)")
    d.add_argument("--stream-tools", action="store_true", help="the server's mode: stream_tools=True (a cut call that was announced is not repeated as text)")
    d.add_argument("--wild", action="store_true", help="random thinking mode and finish reason for the mutants")
    c = sub.add_parser("compare")
    c.add_argument("oracle")
    c.add_argument("rust")
    c.add_argument("--show", type=int, default=8)
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else compare(args)


if __name__ == "__main__":
    main()
