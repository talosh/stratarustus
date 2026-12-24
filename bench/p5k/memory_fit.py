#!/usr/bin/env python3
"""R5K-4: production's longest working memories written once more, with the old and the new instructions.

    memory_fit.py <url> <key> <records.json> <old-template.md> <out.json> [memories, default 3]

The previous memory is a real one (read here, never printed or committed: the output file belongs in raw/), the history after it is made of this repository's
documents as tool results. Sampling and limits are the server's (6,144 tokens and two extensions of 2,048). Printed: length, how it ended, sections present,
and which share of the previous memory's paths, user instructions and pending entries the new one still names."""
import json, os, pathlib, re, sys, time, urllib.request

R = pathlib.Path(__file__).resolve().parents[2]
url, key, records, old_t, out = sys.argv[1:6]
want = int(sys.argv[6]) if len(sys.argv) > 6 else 3
src = (R / "tools/seamless/server/seamless.py").read_text()
ns = {}
exec(re.search(r"^TRIMMED, .*?(?=^[A-Z_]+ = |^# |^class |^def (?!trim_memory))", src, re.S | re.M).group(0), ns)
new_t = (R / "tools/seamless/server/seamless_memory.md").read_text()
heads = re.findall(r"^## (\w+)", new_t, re.M)
recs = sorted(json.load(open(records)), key=lambda x: x["created"])
mems = []
for r in recs:
    m = next((c["content"] for c in r["replacement"] if str(c.get("content")).startswith("[Working memory carried over")), "")
    mems.append(m[m.index("## Objectives"):] if "## Objectives" in m else "")
mems = [m for m in mems if m]
pick = [mems[-4], mems[-9], mems[-16]][:want]                                    # still whole and at the limit; 8K tokens; 5.9K tokens
docs = "\n\n".join((R / f).read_text() for f in ("HANDOVER.md", "docs/Q6_DEPLOYMENT.md", "HARDWARE.md", "ROADMAP.md"))
hist = []
for i in range(9):
    hist += [f'[m{2 * i + 3}] assistant: \n(calls tool read_file with {{"path": "/srv/notes/part-{i}.md"}})', f"[m{2 * i + 4}] tool: {docs[i * 6000:(i + 1) * 6000]}"]


def section(m, name):
    s = re.search(rf"^## {name}[^\n]*\n(.*?)(?=^## |\Z)", m, re.S | re.M)
    return [l for l in (s.group(1) if s else "").split("\n") if l.strip().startswith("-")]


def kept(items, text):
    bare = lambda t: set(re.findall(r"[a-z0-9_./-]{4,}", re.sub(r"\[[^\]]*\]", "", t).lower()))
    have = bare(text)
    return sum(len(bare(i) & have) >= 0.6 * max(1, len(bare(i))) for i in items), len(items)


SEEDS = [int(x) for x in os.environ.get("SEEDS", "1").split(",")]
ARMS = os.environ.get("ARMS", "new,old").split(",")


def ask(arm, i, seed):
    prev, words = pick[i], len(pick[i].split())
    budget, gone = int(4096 * 0.6), 0
    if arm == "new":
        prev, gone = ns["trim_memory"](prev, budget)
    p = f"\nThe previous working memory (update it; keep what still holds):\n<previous>\n{prev}\n</previous>\n"
    body = (open(old_t).read() if arm == "old" else new_t).replace("{previous}", p).replace("{budget}", str(budget)).replace("{history}", "\n\n".join(hist))
    req = {"messages": [{"role": "user", "content": body}], "max_tokens": 10240, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "enable_thinking": False,
           "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    t = time.time()
    a = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}), timeout=280))
    m, u = a["choices"][0]["message"]["content"] or "", a["usage"]
    paths = set(re.findall(r"/[\w.-]+(?:/[\w.-]+)+", pick[i]))
    r = {"arm": arm, "memory": i, "seed": seed, "prev_words": words, "trimmed": gone, "tokens": u["completion_tokens"], "end": a["choices"][0]["finish_reason"],
         "sections": sum(f"## {h}" in m for h in heads), "instructions": kept(section(pick[i], "Instructions"), m), "pending": kept(section(pick[i], "Pending"), m),
         "paths": (sum(p in m for p in paths), len(paths)), "s": round(time.time() - t)}
    print(r, flush=True)
    return {**r, "text": m}


res = [ask(arm, i, seed) for i in range(len(pick)) for arm in ARMS for seed in SEEDS]
json.dump(res, open(out, "w"))
bad = [r for r in res if r["arm"] != "old" and (r["end"] != "stop" or r["sections"] < len(heads) or r["tokens"] > 8192)]                       # one extension of the server's two
print("PASS" if not bad else f"FAIL {len(bad)}")
