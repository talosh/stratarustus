# tokens of real text: strata-api (`--prepare`) against upstream's Python tokenizer (STRATA_TOOLS = its terminal/tools), and two strata-api builds on Qwen4's.
# usage: tok_corpus.py nemo API PACK DIR.. | qwen API_OLD API_NEW PACK DIR..
import json, os, random, subprocess, sys, pathlib
mode = sys.argv[1]
n = 3 if mode == "nemo" else 4
apis, pack, dirs = sys.argv[2:n], pathlib.Path(sys.argv[n]), sys.argv[n + 1:]
rng = random.Random(5)
files = [p for d in dirs for p in pathlib.Path(d).rglob("*") if p.is_file() and p.suffix in (".md", ".py", ".rs", ".hpp", ".cu", ".json", ".ts", ".js", ".sh", ".txt") and p.stat().st_size > 200]
files.sort(); rng.shuffle(files)
texts = []
for p in files:
    t = p.read_bytes()[:200_000].decode("utf-8", "ignore")
    a = rng.randrange(max(1, len(t) - 6000)); texts.append(t[a:a + 6000])
    if len(texts) >= 700: break
# what source trees have little of: scripts, long numbers, white space, combining marks, tags
alphabet = ["a", "Zé", "ÀB", "ß", "ǅ", "ʰ", "ª", "e\u0301", "\u0301", "你好", "日本", "ひらがな", "한국어", "עברית", "العربية", "हिन्दी", "ไทย", "🧪", "👩‍👩‍👧", "1", "12", "123", "1234567", "٣٤", "²", "Ⅷ", " ", "  ", "\t", "\n", "\r\n", "\n\n\n", "\u00a0",
            "\u3000", "\u2028", ".", "...", "//", "/", "'s", "'LL", "_", "-", "<", "[INST]", "[/THINK]", "<|im_end|>", "<think>", "</s>", "{\"a\": 1}", "\x00", "\x1c", "\u200b", "\ufeff"]
for _ in range(1500): texts.append("".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 60))))
ask = "".join(json.dumps({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": t}]}) + "\n" for t in texts)
def run(api):
    r = subprocess.run([api, "--prepare"], input=ask, capture_output=True, text=True, env={**os.environ, "STRATA_API_TOKENIZER": str(pack), "STRATA_API_DIALECT": "mistral" if mode == "nemo" else "qwen4"})
    rows = [json.loads(x) for x in r.stdout.split("\n") if x]
    assert len(rows) == len(texts), (len(rows), r.stderr[-400:])
    return rows
if mode == "qwen":
    a, b = (run(x) for x in apis)
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if any(x.get(k) != y.get(k) for k in ("ids", "effort", "forced", "gen", "error"))]
    print(f"{len(texts)} prompts, {sum(len(x.get('ids', [])) for x in a)} tokens, {len(bad)} differ")
else:
    sys.path.insert(0, os.environ["STRATA_TOOLS"])
    import strata_tokenizer as ST
    vocab = json.loads((pack / "vocab.json").read_text("utf-8")); tokens = [None] * len(vocab)
    for t, i in vocab.items(): tokens[i] = t
    c = json.loads((pack / "tokenizer.json").read_text("utf-8"))
    tok = ST.Tokenizer(tokens, [m for m in (pack / "merges.txt").read_text("utf-8").split("\n") if m], json.loads((pack / "token_type.json").read_text()), c["pre"], c.get("special_ids"))
    bad, total = [], 0
    for i, (t, r) in enumerate(zip(texts, run(apis[0]))):
        ids = r.get("ids")
        if ids is None: bad.append(i); print(r); continue
        got = ids[ids.index(3) + 1:-1]              # between [INST] and [/INST]
        want = tok.encode(t, parse_special=False)
        total += len(want)
        if got != want:
            bad.append(i)
            if len(bad) < 6:
                k = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                print(i, "at", k, [tokens[x] for x in got[k - 1:k + 5]], [tokens[x] for x in want[k - 1:k + 5]])
    print(f"{len(texts)} texts, {total} tokens, {len(bad)} differ")
sys.exit(bool(bad))
