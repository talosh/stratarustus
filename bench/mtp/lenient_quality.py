#!/usr/bin/env python3
"""T043: what lenient draft acceptance costs in answers, at the live sampling settings.

    python3 bench/mtp/lenient_quality.py <out dir> --cfg name:opts ... [--exe BIN] [--seeds 2]

Tasks with answers that can be checked: arithmetic word problems without thinking, harder ones with thinking (answer
and whether the thinking ended inside its budget), facts to find in a passage, JSON to a given shape, and stories
(repetition: share of distinct 4-grams, longest repeated span). Every config sees the same prompts and seeds, in
interleaved order, in one engine process. opts are request keys (e.g. lenient=0.5 mtp_depth=7).
"""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "serve"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "seamless"))
import proto  # noqa: E402
import seamless  # noqa: E402

LIVE = "temperature=1 top_k=20 top_p=0.95"


def tasks(rng: random.Random):
    T = []
    names = ["Mara", "Ivo", "Sena", "Tobi", "Lena", "Oskar", "Yuki", "Rafa"]
    for i in range(30):
        k = i % 3
        if k == 0:
            a, b, c, d, e = rng.randint(12, 40), rng.randint(6, 24), rng.randint(20, 150), rng.randint(2, 9), rng.randint(5, 30)
            q = (f"A shop has {a} boxes with {b} apples each. It sells {c} apples, then receives {d} more boxes of {e} apples "
                 "each. How many apples does it have now?")
            ans = a * b - c + d * e
        elif k == 1:
            n, p, w, r = rng.choice(names), rng.randint(3, 9), rng.randint(110, 480), rng.randint(2, 6)
            q = (f"{n} walks {w} metres to the station {p} times a week and twice as far on each of {r} weekend trips. "
                 "How many metres is that in a week?")
            ans = p * w + r * 2 * w
        else:
            a, b, c = rng.randint(101, 999), rng.randint(11, 99), rng.randint(1000, 9999)
            q = f"Compute {a} * {b} - {c}."
            ans = a * b - c
        T.append(dict(kind="math", think=False, max_new=160, ans=str(ans),
                      msgs=[{"role": "user", "content": q + " Show the steps briefly, then end with a last line 'Answer: <number>'."}]))
    for i in range(8):
        a, b, c, d = rng.randint(1200, 9800), rng.randint(23, 97), rng.randint(3, 19), rng.randint(100, 900)
        q = (f"A warehouse holds {a} crates. Each day {b} crates leave and every {c}th day (days {c}, {2 * c}, ...) an extra "
             f"{d} crates arrive at the end of the day. On which day does the stock first fall below 1000 crates? "
             "End with a last line 'Answer: <day number>'.")
        s, day = a, 0
        while True:
            day += 1
            s -= b
            if s < 1000:
                break
            if day % c == 0:
                s += d
            if day > 100000:
                break
        T.append(dict(kind="think", think=True, max_new=2500, ans=str(day), msgs=[{"role": "user", "content": q}]))
    for i in range(10):
        facts = {}
        lines = []
        for j in range(8):
            who = f"{rng.choice(names)} {rng.choice(['Berg', 'Lund', 'Ota', 'Rossi', 'Novak', 'Haas'])}"
            code = f"{rng.choice('KXQZ')}{rng.randint(100, 999)}-{rng.choice('ABCDEFGH')}{rng.randint(10, 99)}"
            room = rng.randint(100, 950)
            facts[who] = (code, room)
            lines.append(f"{who} holds badge {code} and works in room {room}.")
        filler = " The corridor lights were replaced in spring and the coffee machine was moved twice."
        text = " ".join(l + (filler if j % 3 == 1 else "") for j, l in enumerate(lines))
        for who in rng.sample(sorted(facts), 3):
            T.append(dict(kind="needle", think=False, max_new=40, ans=facts[who][0],
                          msgs=[{"role": "user", "content": f"{text}\n\nWhat is {who}'s badge code? Reply with the code only."}]))
    for i in range(15):
        n, age, city = rng.choice(names), rng.randint(19, 80), rng.choice(["Porto", "Gdansk", "Kobe", "Quito", "Tartu"])
        T.append(dict(kind="json", think=False, max_new=160, ans=dict(name=n, age=age, city=city),
                      msgs=[{"role": "user", "content": f"{n} is {age} and lives in {city}; they like hiking, chess and tea. "
                             "Return only a JSON object with keys name (string), age (integer), city (string) and hobbies "
                             "(a list of exactly 3 strings). No prose, no code fence."}]))
    for topic in ["a lighthouse keeper who finds a map", "a robot learning to bake", "two rivals stuck in a lift",
                  "a town where it never stops snowing", "a violinist who loses her hearing", "the last bookshop on Mars"]:
        T.append(dict(kind="story", think=False, max_new=450, ans=None,
                      msgs=[{"role": "user", "content": f"Write a story of about 300 words about {topic}."}]))
    return T


def last_number(text):
    m = re.findall(r"Answer:\s*\**\s*(-?[\d,]+)", text)
    if not m:
        m = re.findall(r"(-?\d[\d,]*)", text)
    return m[-1].replace(",", "") if m else None


def score(t, text, made, finish):
    if t["kind"] in ("math", "think"):
        body = text.split("</think>")[-1] if t["think"] else text
        ok = last_number(body) == t["ans"]
        out = dict(ok=ok)
        if t["think"]:
            out["ended"] = "</think>" in text
        return out
    if t["kind"] == "needle":
        return dict(ok=t["ans"] in text.strip()[:40])
    if t["kind"] == "json":
        s = text.strip()
        try:
            o = json.loads(s)
            ok = (o.get("name") == t["ans"]["name"] and o.get("age") == t["ans"]["age"] and o.get("city") == t["ans"]["city"]
                  and isinstance(o.get("hobbies"), list) and len(o["hobbies"]) == 3)
        except Exception:
            ok = False
        return dict(ok=ok)
    w = re.findall(r"\w+", text.lower())
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    distinct = len(set(grams)) / max(1, len(grams))
    # longest span of words that occurs twice
    best, seen = 0, {}
    for n in (6, 10, 16, 24):
        rep = any(c > 1 for c in __import__("collections").Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1)).values())
        if rep:
            best = n
    return dict(ok=None, distinct4=distinct, repeat_span=best, words=len(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--sample", default=LIVE)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok, tpl, *_ = seamless.load_text_side()
    T = tasks(random.Random(43))
    if a.only:
        T = [t for t in T if t["kind"] in a.only.split(",")]
    cfgs = [c.split(":", 1) for c in a.cfg]
    rows = []
    with proto.Engine(exe=a.exe, max_context=16384, extra_args=["--no-embed"], log=os.path.join(a.out, "engine.log")) as en:
        for s in range(a.seeds):
            for i, t in enumerate(T):
                ids = tok.encode(tpl.render(t["msgs"], add_generation_prompt=True, enable_thinking=t["think"]), parse_special=True)
                order = cfgs if (s + i) % 2 == 0 else cfgs[::-1]
                for name, opts in order:
                    r = en.gen(ids, t["max_new"], f"{a.sample} seed={1000 + 37 * s + i} {opts}")
                    if r["done"] is None:
                        sys.exit(f"ERR {name} {t['kind']} {r['err']}")
                    d = r["done"]
                    text = tok.decode(r["tokens"]).split("<|im_end|>")[0]
                    row = dict(cfg=name, kind=t["kind"], i=i, seed=s, made=int(d[0]), ms=float(d[3]), finish=d[4],
                               acc=int(d[5]), drafted=int(d[6]), text=text)
                    row.update(score(t, text, int(d[0]), d[4]))
                    rows.append(row)
    json.dump(rows, open(os.path.join(a.out, "rows.json"), "w"))
    report(rows, [c[0] for c in cfgs], a.out)


def report(rows, names, out):
    import statistics as st
    lines = []
    kinds = ["math", "think", "needle", "json", "story"]
    hdr = f"{'':22}" + "".join(f"{n:>14}" for n in names)
    lines.append(hdr)
    for k in kinds:
        R = {n: [r for r in rows if r["cfg"] == n and r["kind"] == k] for n in names}
        if not R[names[0]]:
            continue
        if k == "story":
            lines.append(f"{'story distinct 4-grams':22}" + "".join(f"{st.mean(r['distinct4'] for r in R[n]):14.3f}" for n in names))
            lines.append(f"{'story repeated 16+':22}" + "".join(f"{sum(r['repeat_span'] >= 16 for r in R[n]):>11}/{len(R[n]):<2}" for n in names))
        else:
            lines.append(f"{k + ' correct':22}" + "".join(f"{sum(bool(r['ok']) for r in R[n]):>11}/{len(R[n]):<2}" for n in names))
        if k == "think":
            lines.append(f"{'think ended in budget':22}" + "".join(f"{sum(r['ended'] for r in R[n]):>11}/{len(R[n]):<2}" for n in names))
            lines.append(f"{'think tokens (mean)':22}" + "".join(f"{st.mean(r['made'] for r in R[n]):14.0f}" for n in names))
    tps = lambda n: sum(r["made"] for r in rows if r["cfg"] == n) / sum(r["ms"] for r in rows if r["cfg"] == n) * 1e3
    lines.append(f"{'decode t/s (all)':22}" + "".join(f"{tps(n):14.1f}" for n in names))
    lines.append(f"{'kept / drafted':22}" + "".join(f"{sum(r['acc'] for r in rows if r['cfg'] == n) / max(1, sum(r['drafted'] for r in rows if r['cfg'] == n)):14.2f}" for n in names))
    s = "\n".join(lines)
    print(s)
    open(os.path.join(out, "report.txt"), "w").write(s + "\n")


if __name__ == "__main__":
    main()
