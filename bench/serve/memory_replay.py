#!/usr/bin/env python3
"""T052: replay one memory-writing step of seamless compaction and check that no listed value is dropped.

The prompt is built as serve/seamless.py builds it (same template, record format, budget and sampling) from a previous
memory that lists many values and a stretch of tool turns that adds a few more. A run passes when every old and new
value is written out in the new memory.

    memory_replay.py --url http://127.0.0.1:8097 --journal seamless/journal.jsonl --arm old=A.md --arm new=B.md --out f.json
"""
import argparse, json, random, re, urllib.request
from pathlib import Path

BACKREF = re.compile(r"previous(ly)? memory|as previously|previously (recorded|listed|noted)|see (previous|above|earlier)", re.I)
CODE = re.compile(r"Locker (\d+):\s*\*{0,2}(\d{4})")


def history(corpus, rng, first_locker, turns):
    recs, new, pos, n = [], [], rng.randrange(len(corpus) // 2), first_locker
    for t in range(turns):
        body, pos = corpus[pos:pos + 9000], pos + 9000
        path = f"/srv/notes/part-{n * 6 - 5 + t:04d}.txt"
        if t % 6 == 1:
            code = str(rng.randint(1000, 9999))
            body = f"IMPORTANT: the code for locker {n} is {code}.\n\n{body}"
            new.append(code)
            n += 1
        recs.append(f'[m{2 * t + 2}] assistant: \n(calls tool read_notes with {json.dumps({"path": path})})')
        recs.append(f"[m{2 * t + 3}] tool: {body}")
    return "\n\n".join(recs), new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8097")
    ap.add_argument("--journal", required=True)
    ap.add_argument("--corpus", nargs="+", required=True, help="text files that stand in for the notes")
    ap.add_argument("--arm", action="append", required=True, help="name=prompt-template.md")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--memories", type=int, default=3)
    ap.add_argument("--turns", type=int, default=21)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corpus = "".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in a.corpus)
    arms = [(x.split("=", 1)[0], Path(x.split("=", 1)[1]).read_text(encoding="utf-8")) for x in a.arm]
    # previous memories: the ones that write out the most values
    mems = []
    for line in Path(a.journal).read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("kind") != "done" or "memory" not in e or BACKREF.search(e["memory"]):
            continue
        codes = CODE.findall(e["memory"])
        if codes and [int(k) for k, _ in codes] == list(range(1, len(codes) + 1)):
            mems.append((len(codes), e["memory"], [c for _, c in codes]))
    mems = sorted(mems, key=lambda m: m[0])[-a.memories:]
    rows = []
    for mi, (count, mem, old) in enumerate(mems):
        hist, new = history(corpus, random.Random(100 + mi), count + 1, a.turns)
        prev = f"\nThe previous working memory (update it; keep what still holds):\n<previous>\n{mem}\n</previous>\n"
        for seed in range(1, a.seeds + 1):
            for name, tpl in (arms if seed % 2 else arms[::-1]):
                body = tpl.replace("{previous}", prev).replace("{budget}", str(int(4096 * 0.6))).replace("{history}", hist)
                req = {"messages": [{"role": "user", "content": body}], "max_tokens": 6144, "temperature": 0.6,
                       "top_p": 0.95, "top_k": 20, "seed": seed, "chat_template_kwargs": {"enable_thinking": False}}
                r = urllib.request.urlopen(urllib.request.Request(
                    a.url + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=900)
                j = json.load(r)
                out = j["choices"][0]["message"].get("content") or ""
                lost = [c for c in old + new if c not in out]
                row = {"arm": name, "memory": mi, "seed": seed, "values": len(old) + len(new), "lost": len(lost),
                       "backref": bool(BACKREF.search(out)), "tokens": j.get("usage", {}).get("completion_tokens"),
                       "prompt_tokens": j.get("usage", {}).get("prompt_tokens"), "text": out}
                rows.append(row)
                print({k: v for k, v in row.items() if k != "text"}, flush=True)
                Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, _ in arms:
        rs = [r for r in rows if r["arm"] == name]
        print(f"{name}: all values kept {sum(not r['lost'] for r in rs)}/{len(rs)}, values lost "
              f"{sum(r['lost'] for r in rs)}/{sum(r['values'] for r in rs)}, back-references {sum(r['backref'] for r in rs)}")


if __name__ == "__main__":
    main()
