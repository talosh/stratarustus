#!/usr/bin/env python3
"""Generate offline prompt parity expectations with the pinned Python server code."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("terminal", type=Path, help="pinned Strata terminal directory")
    parser.add_argument("tokenizer", type=Path, help="the Q6 pack tokenizer directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.terminal))
    sys.path.insert(0, str(args.terminal / "tools"))
    from serve.frontend import ChatTemplate, literal_tags, mark_think_literals
    from serve.frontend import use_family, openai_to_messages, unmark_think_literals
    from strata_tokenizer import Tokenizer

    directory = args.tokenizer
    vocab = json.loads((directory / "vocab.json").read_text())
    tokens = sorted(vocab, key=vocab.get)
    tok = Tokenizer(tokens, (directory / "merges.txt").read_text().splitlines(),
                    json.loads((directory / "token_type.json").read_text()), pre="qwen4")
    template = ChatTemplate(directory / "chat_template.jinja")
    use_family("qwen4")
    tags = literal_tags(tok.control_tokens)

    def message(role, content):
        return {"role": role, "content": content}

    tools = [{"type": "function", "function": {"name": "lookup",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                             "limit": {"type": "integer"}}}}}]

    def call(call_id, arguments):
        return {"id": call_id, "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps(arguments)}}

    requests = [
        {"messages": [message("user", "Hello café Cafe\u0301 你好 👩‍💻\n\tWe've  spaced  １２３!\n  ")]},
        {"messages": [message("developer", "Be brief."), message("system", "Late context."),
                      message("user", "Quote <|im_start|> <|im_end|> <think></think> <tool_call>.")],
         "reasoning_effort": "off"},
        {"messages": [message("user", [{"type": "text", "text": "Chunk "},
                                         {"type": "text", "text": "message  🧪"}])],
         "reasoning_effort": "low"},
        {"messages": [message("user", "Check both cities."),
                      dict(message("assistant", ""), reasoning_content="Think carefully",
                           tool_calls=[call("first", {"city": "Paris", "limit": 3}),
                                       call("second", {"city": "Zürich", "limit": 1})]),
                      dict(message("tool", "No results <think>"), tool_call_id="second"),
                      dict(message("tool", "Three results"), tool_call_id="first"),
                      message("user", "Summarize.")], "tools": tools, "reasoning_effort": "max"},
        {"messages": [message("user", ("玫瑰语言模型" * 1024) + "\n\v \u00a0")]},
    ]
    fixtures = []
    for request in requests:
        messages, tools, options = openai_to_messages(request)
        messages, tools, _ = mark_think_literals(messages, tools, tags)
        rendered, plain = unmark_think_literals(template.render(messages, tools, **options), tags)
        ids = tok.encode(rendered, parse_special=True, plain=plain)
        decoded = b"".join(map(tok.token_bytes, ids))
        fixtures.append(dict(request=request, rendered=rendered, ids=ids, decoded=list(decoded)))
    print(json.dumps(fixtures, ensure_ascii=False))


if __name__ == "__main__":
    main()
