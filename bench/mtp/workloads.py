#!/usr/bin/env python3
"""Q6F-D: decode workloads for MTP studies (chat-formatted prompts, thinking off, written for this repo).

usage: workloads.py <out dir> [--long-doc <.tokens file> --long-n 32768]
Writes <name>.tokens (comma-separated ids) per workload. The texts below are this project's own; the long-document
workload reuses a source-code fixture from bench/ctx/make_fixture.py (pinned upstream sources, MIT).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
import tok_ids  # noqa: E402

TK = os.environ.get("TK", "")  # the model pack's tokenizer directory (host-specific: set TK)
IM_START, IM_END = 248045, 248046

SYSTEM = "You are a helpful assistant."
WORKLOADS = {
    "code": "Write a Python module implementing an LRU cache class with get, put and resize methods, type hints, docstrings, "
            "and a set of pytest unit tests covering eviction order, resizing and edge cases.",
    "prose": "Explain to a new engineer how a CPU cache hierarchy works: cache lines, associativity, write-back versus "
             "write-through, and how false sharing hurts multithreaded programs. Use clear paragraphs, no lists.",
    "json": "Return a JSON array of 25 objects describing fictional library books. Each object has the fields id (integer), "
            "title, author, year (integer), isbn, genres (array of strings), available (boolean) and shelf (string like 'B-12'). "
            "Output only the JSON.",
    "math": "Solve step by step, showing every intermediate calculation: a tank holds 1200 litres and is filled by two pipes "
            "at 35 and 50 litres per minute while a drain empties 20 litres per minute. Starting empty, when is it full? "
            "Then compute how long it takes if the first pipe stops after 10 minutes.",
    "tool": None,  # built below (tool definitions in the system turn)
    "chat": "I just moved to a new city and I want to make friends who like hiking and board games. I am a bit shy. "
            "What would you suggest I do over the next couple of months?",
    "entropy": "Generate 60 random-looking passwords, one per line, each 16 characters mixing upper and lower case letters, "
               "digits and symbols. No commentary.",
}
TOOLS = (
    "You can call tools. Available tools (JSON schema):\n"
    '{"name": "search_files", "description": "Search the repository for a regex", "parameters": {"type": "object", '
    '"properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}\n'
    '{"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": '
    '{"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["path"]}}\n'
    "To call a tool, answer with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> blocks, one per call."
)
TOOL_USER = ("Find where the KV cache page size is defined in this repository, read the surrounding code, and tell me what it is. "
             "Start by calling the tools you need; make three calls in parallel.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--long-doc", default="")
    ap.add_argument("--long-n", type=int, default=32768)
    a = ap.parse_args()
    tk = tok_ids.load(TK)
    enc = tk.encode
    nl = enc("\n")

    def turn(role, ids):
        return [IM_START] + enc(role) + nl + ids + [IM_END] + nl

    hdr = [IM_START] + enc("assistant") + nl + enc("<think>\n\n</think>\n\n")
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for name, text in WORKLOADS.items():
        if name == "tool":
            ids = turn("system", enc(SYSTEM + "\n\n" + TOOLS)) + turn("user", enc(TOOL_USER)) + hdr
        else:
            ids = turn("system", enc(SYSTEM)) + turn("user", enc(text)) + hdr
        out[name] = ids
    if a.long_doc:
        doc = [int(x) for x in open(a.long_doc).read().split(",")][1:][: a.long_n]
        out["longdoc"] = turn("system", enc(SYSTEM)) + turn("user", doc + enc(
            "\n\nList the ten most important functions or classes in the code above, each with a one-line description.")) + hdr
    for name, ids in out.items():
        with open(os.path.join(a.out, f"{name}.tokens"), "w") as f:
            f.write(",".join(map(str, [2] + ids)))
        print(f"{name}: {len(ids) + 1} tokens")


if __name__ == "__main__":
    main()
