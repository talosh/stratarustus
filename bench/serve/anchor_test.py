"""SC144-4: two conversations that share a long system prompt, alternated; then the same request cold.

    python bench/serve/anchor_test.py --url http://127.0.0.1:8097 --log <engine.log> --out <dir>

Each request is greedy, thinking off, 48 new tokens. Order: A1 B1 A2 B2 A3 B3, then X (an unrelated short system
prompt: the engine's state is replaced) and B3 again (read cold). Reports each request's time to first token, how the
engine served it (the `-> fresh | restore N | resume | adopt` of its GEN line) and whether B3 after the anchor restore
equals B3 read cold.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path


def chat(url, messages):
    body = {"messages": messages, "max_tokens": 48, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ttft, text = time.monotonic(), None, []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
    return "".join(text), ttft, time.monotonic() - t0


def system_prompt(n_words):
    """A deterministic, varied text of about n_words words (tool docs style)."""
    words = ["parameter", "returns", "string", "integer", "optional", "the", "order", "market", "price", "limit",
             "symbol", "account", "position", "venue", "maker", "taker", "fee", "window", "cycle", "report"]
    out = []
    for i in range(n_words):
        out.append(words[(i * 7 + i // 13) % len(words)] + (f" {i}" if i % 17 == 0 else ""))
        if i % 23 == 22:
            out.append(".\n")
    return "You are a careful trading agent. Tool reference:\n" + " ".join(out)


def gen_lines(log, start):
    with open(log, errors="replace") as f:
        f.seek(start)
        return [l.strip() for l in f if "[serve] GEN prompt" in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8097")
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", type=int, default=9000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sysmsg = {"role": "system", "content": system_prompt(a.words)}
    conv = {"A": [sysmsg], "B": [sysmsg]}
    asks = {"A": ["Summarise the venue rules in one line.", "Which parameter sets the limit?", "Name one fee."],
            "B": ["List three symbols you would watch.", "What does a maker order do?", "Give one risk."]}
    rows, texts = [], {}
    for step in range(3):
        for name in ("A", "B"):
            conv[name] = conv[name] + [{"role": "user", "content": asks[name][step]}]
            pos = Path(a.log).stat().st_size
            text, ttft, wall = chat(a.url, conv[name])
            time.sleep(0.5)
            g = gen_lines(a.log, pos)
            rows.append({"req": f"{name}{step + 1}", "ttft_s": ttft, "wall_s": wall, "engine": g[-1].split("-> ")[-1] if g else None,
                         "gen": g[-1] if g else None})
            texts[f"{name}{step + 1}"] = text
            print(json.dumps(rows[-1]))
            conv[name] = conv[name] + [{"role": "assistant", "content": text}]
    # replace the engine's state, then B3 cold
    chat(a.url, [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say ok."}])
    pos = Path(a.log).stat().st_size
    cold, ttft, wall = chat(a.url, conv["B"][:-1])
    time.sleep(0.5)
    g = gen_lines(a.log, pos)
    rows.append({"req": "B3-cold", "ttft_s": ttft, "wall_s": wall, "engine": g[-1].split("-> ")[-1] if g else None, "gen": g[-1] if g else None})
    print(json.dumps(rows[-1]))
    same = cold == texts["B3"]
    summary = {"rows": rows, "b3_after_anchor_equals_cold": same, "b3": texts["B3"], "b3_cold": cold}
    (out / "anchor.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("B3 after the anchor restore equals B3 cold:", same)


if __name__ == "__main__":
    main()
