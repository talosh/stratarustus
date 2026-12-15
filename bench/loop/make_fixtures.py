#!/usr/bin/env python3
"""PP-19 / PP-20 fixtures: a coding agent's turn after a context compaction, whose thinking loops.

The thinking is the loop the owner pasted on 2026-12-15 (its visible part: 72 short sentences, each followed by a blank
line), after a one-paragraph plan, as fixed text (teacher-forced). In this template thinking starts right after <think>
and ends with </think> right after its last sentence (reasoning | trim + '</think>'), so a sentence end offers the
choice "\n\n" (go on) or </think> (leave): row a, after the period. Row b, after the blank line, can leave too. The prompt is a coding agent's: a system message,
three tools, and the compaction summary as the user turn. The long fixtures add read_file calls whose results are this
repository's own files at commit ce5248f (public), so the thinking starts near 8K and 32K tokens.

Rendered with the chat template the production server loads (pack/tokenizer/chat_template.jinja; effort "high", the
server's default; the server's Jinja settings, serve/frontend.py ChatTemplate) and tokenized with upstream's tokenizer
of record (bench/oracle/tok_ids.py), no BOS: what the server sends the engine for a chat.

usage: make_fixtures.py <pack tokenizer dir> <out dir>        (upstream/.venv/bin/python: jinja2)
writes <out>/<name>.tokens (comma-separated ids) and <out>/<name>.json (the rows to score; read by loop_odds.py):
  loop-s, loop-8k, loop-32k   the plan, then the 72 loop sentences
  exit-s                      the plan, then leaving ("</think><tool_call>..."): the healthy case
  loopexit-s                  the plan, 36 loop sentences, then leaving
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/oracle"))
import tok_ids  # noqa: E402

FILES_COMMIT = "ce5248f"
SAMPLING = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}   # serve/qwen4_dialect.py: thinking defaults
THINK_START, THINK_END, PARA = 248068, 248069, 271                           # <think>, </think>, "\n\n" (checked)

SYSTEM = ("You are a coding agent working in a Git repository. Use the tools to read files, write files and run "
          "commands. Keep going until the task is done; do not stop to ask questions.")

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the repository root."}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a text file in the repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the repository root."},
            "content": {"type": "string", "description": "The full new content of the file."}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run", "description": "Run a shell command in the repository and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

SUMMARY = """This session continues an earlier conversation that ran out of context. Summary of the earlier conversation:

1. Task: compare three variants (A, B, C) of the expert matmul kernel on the GPU and write the results to bench/runs/k7/README.md.
2. Done: built the binary; ran A, B and C five times each, interleaved; every run passed the bit-for-bit check. The raw timings are in bench/runs/k7/raw/ and the configuration in bench/runs/k7/config.txt.
3. Results, median ms per call: A 12.41, B 11.87, C 12.02. B is the fastest, 4.4% under A; C is within the run-to-run spread of B.
4. Next step: write bench/runs/k7/README.md with a table (variant, median ms, ratio to A) and a one-line conclusion, then commit it.

Continue from where the earlier conversation stopped. Do not ask questions and do not repeat this summary: carry out the next step."""

PLAN = ("The summary has everything the file needs: medians of 12.41, 11.87 and 12.02 ms for A, B and C, so the ratios "
        "to A are 1.000, 0.956 and 0.969. B is the fastest and C is within the spread of B. I'll write "
        "bench/runs/k7/README.md with the table and a one-line conclusion, then commit.\n\nLet me write the file.")

# the owner's paste, in order (the visible part of the loop; it had started earlier)
LOOP = """Let me produce.|Done.|Let me write the file.|Now.|Producing.|Let me write.|OK.|Writing.|Let me produce.|Final.|
Now.|Let me write.|Producing.|Writing the file.|Let me go.|OK.|Let me write.|Now.|Producing the call.|Writing.|
Let me produce.|Done.|Let me write.|Final.|Now.|Writing.|Let me produce.|OK.|Let me write the file.|Now.|Producing.|
Let me write.|Writing.|Let me go.|Final.|Producing the call.|Let me write.|OK.|Now.|Writing the file.|Let me produce.|
Done.|Let me write.|Now.|Producing.|Let me write.|OK.|Writing.|Let me produce.|Final.|Now.|Let me write the file.|
Producing.|Writing.|Let me go.|OK.|Let me write.|Now.|Producing the call.|Let me write.|Done.|Writing.|Let me produce.|
Final.|Now.|Let me write.|OK.|Producing.|Writing the file.|Let me go.|Let me just write it.|
I'm clearly stuck in a loop. Let me produce the output.""".replace("\n", "").split("|")

# the long fixtures: read_file calls before the thinking (the agent re-reads sources after the compaction)
READS = [
    ("crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu", "The variants change the expert matmul. I'll read its kernel first so the table names them right."),
    ("crates/wm-cuda/kernels/prefill.cu", "The prompt kernels share the tile code; I'll check them too."),
    ("crates/wm-engine/src/tp/prefill.rs", "Now where the engine launches them, to describe the setting."),
    ("crates/wm-cuda/src/lib.rs", "And the launch wrappers, for the parameter names."),
    ("crates/wm-engine/src/tp/mtp.rs", "One more: the drafter path uses the same kernel."),
]
README_START = "# k7: expert matmul variants\n\n| variant | median ms | ratio to A |\n|---|---|---|\n| A | 12.41 | 1.000 |\n"


class Generation(Extension):
    """{% generation %} ... {% endgeneration %} renders its body (as serve/frontend.py's _GenerationExtension)."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def template(tdir):
    def raise_exception(message):
        raise ValueError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string((Path(tdir) / "chat_template.jinja").read_text(encoding="utf-8"))


def byte_decoder():
    """GPT-2 byte-level alphabet: vocab string -> bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def single_newline_ids(tdir):
    """Ids whose text is one newline, possibly with spaces or tabs around it (the step before </think>)."""
    vocab = json.loads((Path(tdir) / "vocab.json").read_text(encoding="utf-8"))
    dec = byte_decoder()
    out = []
    for s, i in vocab.items():
        try:
            t = bytes(dec[ch] for ch in s).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        if t.count("\n") == 1 and t.strip(" \t") == "\n":
            out.append(i)
    return sorted(out)


def messages(reads):
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": SUMMARY}]
    for path, why, text in reads:
        m.append({"role": "assistant", "content": "", "reasoning_content": why, "tool_calls": [
            {"type": "function", "function": {"name": "read_file", "arguments": {"path": path}}}]})
        m.append({"role": "tool", "content": text})
    return m


def exit_tail(tpl, reasoning):
    """The model's own text for leaving: reasoning, </think>, the start of the write_file call, as the template renders
    a finished turn (so the fixture follows the format the model was trained on)."""
    m = messages([]) + [{"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [
        {"type": "function", "function": {"name": "write_file",
                                          "arguments": {"path": "bench/runs/k7/README.md", "content": README_START}}}]}]
    full = tpl.render(messages=m, tools=TOOLS, add_generation_prompt=False, reasoning_effort="high")
    turn = full[full.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n"):]
    head = "<think>" + reasoning + "</think>"
    assert turn.startswith(head), turn[:200]
    rest = turn[len(head):]
    cut = rest.index("</parameter>\n") + len("</parameter>\n")            # through the path parameter
    assert rest.startswith("<tool_call>\n<function=write_file>\n<parameter=path>\n"), rest[:120]
    return reasoning + "</think>" + rest[:cut]


def file_at(path):
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{FILES_COMMIT}:{path}"], check=True,
                          capture_output=True, text=True).stdout


def enc(tok, text):
    """As the server encodes a rendered chat: special tokens parsed (serve/server.py, parse_special=True)."""
    return tok.encode(text, parse_special=True)


def build(tok, tpl, name, thinking, reads, kind, nl_ids):
    prompt = tpl.render(messages=messages(reads), tools=TOOLS, add_generation_prompt=True, reasoning_effort="high")
    assert prompt.endswith("<|im_start|>assistant\n<think>"), prompt[-80:]
    # the server passes message texts as `plain` (never parsed for special tokens): equal here when none holds one
    for text in [SYSTEM, SUMMARY, PLAN, *LOOP] + [r[2] for r in reads] + [r[1] for r in reads]:
        assert not any(t in text for t in tok.special_tokens), "a message text holds a special-token string"
    p_ids, ids = enc(tok, prompt), enc(tok, prompt + thinking)
    assert ids[:len(p_ids)] == p_ids, f"{name}: the thinking merges with the prompt's last token"
    t0 = len(p_ids)                                    # first thinking token; the row that predicts it is t0 - 1
    n = len(ids)
    breaks = [j for j in range(t0, n - 1) if ids[j] == PARA]
    labels = ["plan", "onset"] + [f"loop {k}" for k in range(len(breaks) - 2)]
    dec = [{"label": labels[i], "row_a": j - 1, "row_b": j} for i, j in enumerate(breaks)]
    ex = []
    if kind == "exit":
        jt = ids.index(THINK_END, t0)
        ex.append({"label": "leave", "row_a": jt - 1})                     # the row that predicts </think>
    assert ids[t0 - 1] == THINK_START and THINK_END not in ids[t0:n - 1 if kind == "loop" else ids.index(THINK_END, t0)]
    return ids, {
        "name": name, "n": n, "think_start": t0, "score_tail": n - t0 + 1,
        "decisions": dec, "exits": ex, "exit_ids": [THINK_END], "newline_ids": nl_ids,
        "sampling": SAMPLING, "loop_sentences": LOOP,
        "reads": [r[0] for r in reads], "files_commit": FILES_COMMIT if reads else None,
    }


def fill(tok, tpl, target, thinking):
    """READS in order, the last one cut at a line, until prompt + thinking is about `target` tokens."""
    reads = []
    for path, why in READS:
        text = file_at(path)
        trial = reads + [(path, why, text)]
        n = len(enc(tok, tpl.render(messages=messages(trial), tools=TOOLS, add_generation_prompt=True,
                                    reasoning_effort="high") + thinking))
        if n <= target:
            reads = trial
            continue
        lines = text.split("\n")
        lo, hi = 0, len(lines)
        while lo < hi:                                 # the most lines that still fit
            mid = (lo + hi + 1) // 2
            t = reads + [(path, why, "\n".join(lines[:mid]))]
            m = len(enc(tok, tpl.render(messages=messages(t), tools=TOOLS, add_generation_prompt=True,
                                        reasoning_effort="high") + thinking))
            lo, hi = (mid, hi) if m <= target else (lo, mid - 1)
        return reads + [(path, why, "\n".join(lines[:lo]))]
    raise SystemExit(f"READS are too short for {target} tokens")


def main():
    tdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok, tpl = tok_ids.load(tdir), template(tdir)
    for s, want in (("<think>", THINK_START), ("</think>", THINK_END), ("\n\n", PARA)):
        assert enc(tok, s) == [want], (s, enc(tok, s))
    assert len(LOOP) == 72, len(LOOP)
    nl_ids = single_newline_ids(tdir)
    loop = PLAN + "\n\n" + "\n\n".join(LOOP) + "\n\nLet"          # "Let": a token after the last blank line
    pack = {f: hashlib.sha256((tdir / f).read_bytes()).hexdigest()[:16]
            for f in ("chat_template.jinja", "vocab.json", "merges.txt", "tokenizer.json", "token_type.json")}
    todo = [("loop-s", loop, [], "loop"),
            ("exit-s", exit_tail(tpl, PLAN), [], "exit"),
            ("loopexit-s", exit_tail(tpl, PLAN + "\n\n" + "\n\n".join(LOOP[:36])), [], "exit"),
            ("loop-8k", loop, fill(tok, tpl, 8192, loop), "loop"),
            ("loop-32k", loop, fill(tok, tpl, 32768, loop), "loop")]
    for name, thinking, reads, kind in todo:
        ids, meta = build(tok, tpl, name, thinking, reads, kind, nl_ids)
        text = ",".join(map(str, ids))
        meta["tokens_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        meta["pack_sha256"] = pack
        (out / f"{name}.tokens").write_text(text + "\n")
        (out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"{name}: {meta['n']} tokens, thinking from {meta['think_start']}, score_tail {meta['score_tail']}, "
              f"{len(meta['decisions'])} sentence ends, {len(meta['exits'])} exit point(s), reads {meta['reads']}")
    print(f"single-newline ids: {nl_ids}")


if __name__ == "__main__":
    main()
