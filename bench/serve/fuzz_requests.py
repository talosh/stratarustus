#!/usr/bin/env python3
"""Random chat requests for the Python-against-Rust prompt comparison (rust_corpus_check.py --extra FILE).

    fuzz_requests.py --n 2000 --seed 1 > fuzz-1.jsonl

Valid-looking requests with the odd corners a client could send: roles in odd places, content as text, parts, null or empty, special-token text,
reasoning content, tool calls with arguments as a string or an object, tool results with missing or wrong ids, tool lists and choices, sampling fields
as numbers, strings, floats or null, token limits of every shape, effort words, template kwargs. Both servers get the same line; the checker compares
the ids of the prompt, the sampling words of the GEN line and whether the request is refused.
"""
import argparse
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rng = random.Random(a.seed)
WORDS = "alpha beta gamma delta lock key desk shelf crate 42 7.5 naïve café 你好 🧪 x=1; end".split()
SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>"]


def text():
    parts = []
    for _ in range(rng.randint(0, 14)):
        r = rng.random()
        parts.append(rng.choice(SPECIAL) if r < 0.12 else rng.choice(["\n", "\n\n", "  ", "\t"]) if r < 0.2 else rng.choice(WORDS))
    return rng.choice([" ", ""]).join(parts) if rng.random() < 0.3 else " ".join(parts)


def content(allow_null=True):
    r = rng.random()
    if r < 0.6:
        return text()
    if r < 0.7:
        return ""
    if r < 0.78 and allow_null:
        return None
    if r < 0.9:
        return [{"type": "text", "text": text()} for _ in range(rng.randint(1, 3))]
    return [text(), {"type": "text", "text": text()}]


def call(i):
    args = rng.choice([{"city": rng.choice(WORDS), "days": rng.randint(0, 9)}, {}, {"q": text()}])
    return {"id": f"call_{i}" if rng.random() < 0.9 else None, "type": "function",
            "function": {"name": rng.choice(["get_weather", "run_shell", "write_file", "lookup"]), "arguments": json.dumps(args) if rng.random() < 0.85 else args}}


def messages():
    out = []
    if rng.random() < 0.5:
        out.append({"role": rng.choice(["system", "system", "developer"]), "content": content(False)})
    pending = []
    for _ in range(rng.randint(1, 8)):
        role = rng.choices(["user", "assistant", "tool", "system", "developer"], [5, 5, 3, 0.4, 0.4])[0]
        if role == "assistant":
            m = {"role": "assistant", "content": content()}
            if rng.random() < 0.35:
                m["tool_calls"] = [call(len(out) * 3 + k) for k in range(rng.randint(1, 3))]
                pending = [c["id"] for c in m["tool_calls"]]
                if rng.random() < 0.7:
                    m["content"] = rng.choice([None, "", text()])
            if rng.random() < 0.3:
                m["reasoning_content"] = rng.choice([text(), None, ""])
            if rng.random() < 0.05:
                m["name"] = "bot"
        elif role == "tool":
            tid = pending.pop(0) if pending and rng.random() < 0.8 else rng.choice([None, "call_x", "call_1"])
            m = {"role": "tool", "content": content(False)}
            if tid is not None or rng.random() < 0.3:
                m["tool_call_id"] = tid
            if rng.random() < 0.15:
                m["name"] = rng.choice(["get_weather", "run_shell"])
        else:
            m = {"role": role, "content": content(False)}
            if rng.random() < 0.05:
                m["name"] = "someone"
        out.append(m)
    if rng.random() < 0.85 and out[-1]["role"] != "user":
        out.append({"role": "user", "content": text() or "hi"})
    return out


def tools():
    defs = []
    for _ in range(rng.randint(1, 3)):
        defs.append({"type": "function", "function": {
            "name": rng.choice(["get_weather", "run_shell", "write_file", "lookup", "q"]),
            "description": rng.choice([text(), "", None]),
            "parameters": rng.choice([{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]},
                                      {"type": "object", "properties": {}}, {"type": "object", "properties": {"cmd": {"type": "string", "description": text()}}}])}})
    return defs


def number(lo, hi, integer=False):
    r = rng.random()
    v = rng.randint(int(lo), int(hi)) if integer else round(rng.uniform(lo, hi), rng.choice([0, 1, 2, 3]))
    if r < 0.8:
        return v
    if r < 0.88:
        return str(v)
    if r < 0.94:
        return None
    return rng.choice([True, float(v), -v, hi * 100])


def request():
    req = {"model": rng.choice(["qwen4-35b-a3b-ud-q6_k_xl", "qwen4-35b-a3b-ud-q6_k_xl", "other", ""]), "messages": messages()}
    for key, lo, hi, integer in (("temperature", 0, 2, False), ("top_p", 0.01, 1, False), ("top_k", 1, 64, True), ("min_p", 0, 1, False), ("seed", 0, 99999, True),
                                 ("presence_penalty", -2, 2, False), ("frequency_penalty", -2, 2, False), ("repetition_penalty", 0.5, 2, False)):
        if rng.random() < 0.3:
            req[key] = number(lo, hi, integer)
    for key in ("max_tokens", "max_completion_tokens"):
        if rng.random() < 0.25:
            req[key] = rng.choice([number(1, 4000, True), -1, 0, 1, 10 ** 7, "50", 64.0, 64.5, None, True, [], "x"])
    if rng.random() < 0.4:
        req["tools"] = tools()
        if rng.random() < 0.6:
            req["tool_choice"] = rng.choice(["auto", "none", "required", {"type": "function", "function": {"name": req["tools"][0]["function"]["name"]}},
                                             {"type": "function", "function": {"name": "nope"}}, "bad", None, 7])
    if rng.random() < 0.3:
        req["reasoning_effort"] = rng.choice(["low", "medium", "high", "xhigh", "max", "none", "off", "minimal", "", None, "weird", False, 3])
    if rng.random() < 0.3:
        k = {}
        if rng.random() < 0.6:
            k["enable_thinking"] = rng.choice([True, False, None, "false", 0])
        if rng.random() < 0.4:
            k["reasoning_effort"] = rng.choice(["low", "high", "none", "xhigh", "", None])
        if rng.random() < 0.2:
            k["preserve_thinking"] = rng.choice([True, False])
        req["chat_template_kwargs"] = k
    if rng.random() < 0.15:
        req["stop"] = rng.choice(["\n\n", ["END", "STOP"], "", None, 5])
    if rng.random() < 0.1:
        req["logprobs"] = rng.choice([True, False, 3])
        if rng.random() < 0.7:
            req["top_logprobs"] = rng.choice([0, 3, 20, 21, -1, "5"])
    if rng.random() < 0.08:
        req["logit_bias"] = rng.choice([{"1000": -5}, {"1000": 5, "2000": -100}, {"x": 1}, {"1000": 500}, {}])
    if rng.random() < 0.3:
        req["stream"] = True
    if rng.random() < 0.05:
        req["user"] = "u1"
    if rng.random() < 0.05:
        req["n"] = rng.choice([1, 2])
    return req


for i in range(a.n):
    print(json.dumps(request(), ensure_ascii=False))
