#!/usr/bin/env python3
"""PP-Q: task-level quality of an engine setting (docs/P5000_ACTIVATION_PRECISION.md), next to KL against the exact
reference. Every item has a checkable answer and is generated from a seed (nothing downloaded, nothing to leak):

  arith   60  multi-digit products, sums, mixed expressions; answer = the exact integer
  json    40  extract fields from a generated order note into JSON; answer = parsed and equal on every field
  code    24  small Python functions, run against hidden tests (subprocess, isolated, 5 s timeout)
  needle  2x8 eight needles in a 32K and a 96K source haystack (bench/ctx/make_fixture.py), one question per needle,
              each resuming the shared prefix; answer = the 5-digit code
  free    24  open prompts (code, prose, math, tool use); 256 greedy tokens, compared with the exact arm (agreement)

Greedy, thinking off (the template's `effort == 'off'` form), MTP as served. One engine process per arm.

usage:
  tasks.py prep <tokenizer dir> <out dir>                 items + token ids (out dir outside git: ids of the haystack)
  tasks.py run  <out dir> <arm> <strata-wm> <trunk> <ple> [ENV=val ...]   -> <out dir>/<arm>.jsonl
  tasks.py score <out dir> <arm,arm,...> [--ref exact] [--base int8]
Run with upstream/.venv/bin/python (prep needs the tokenizer); run / score need only the standard library.
"""
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IM_START, IM_END, THINK, ENDTHINK, BOS = 248045, 248046, 248068, 248069, 2


# ---------------------------------------------------------------- items
def arith_items(rng):
    out = []
    for i in range(60):
        k = i % 4
        if k == 0:
            a, b = rng.randrange(1000, 9999), rng.randrange(100, 999)
            q, v = f"{a} * {b}", a * b
        elif k == 1:
            xs = [rng.randrange(100, 99999) for _ in range(6)]
            q, v = " + ".join(map(str, xs)), sum(xs)
        elif k == 2:
            a, b, c = rng.randrange(100, 999), rng.randrange(10, 99), rng.randrange(1000, 99999)
            q, v = f"{a} * {b} - {c}", a * b - c
        else:
            a, b, c, d = (rng.randrange(10, 999) for _ in range(4))
            q, v = f"({a} + {b}) * ({c} - {d})", (a + b) * (c - d)
        out.append({"id": f"arith{i}", "task": "arith", "answer": v,
                    "prompt": f"Compute {q}. Reply with only the final integer, no words, no separators."})
    return out


FIRST = ["Marta", "Kenji", "Oluwaseun", "Ines", "Dmytro", "Priya", "Tomasz", "Aiko", "Rafael", "Leila", "Bjorn", "Chiara"]
LAST = ["Kowalczyk", "Watanabe", "Adeyemi", "Ferreira", "Bondarenko", "Raman", "Nowak", "Sato", "Oliveira", "Haddad", "Lund", "Ricci"]
CITY = ["Tbilisi", "Porto", "Gdansk", "Osaka", "Lviv", "Kochi", "Bergen", "Lagos", "Valparaiso", "Tunis", "Graz", "Cusco"]
ITEM = ["desk lamps", "ceramic mugs", "drill bits", "notebooks", "bike chains", "tea tins", "USB cables", "wool scarves"]


def json_items(rng):
    out = []
    for i in range(40):
        rec = {"name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "age": rng.randrange(19, 88),
               "city": rng.choice(CITY), "quantity": rng.randrange(2, 400), "item": rng.choice(ITEM),
               "total": round(rng.randrange(1000, 9999999) / 100, 2)}
        oid = rng.randrange(10000, 99999)
        dist = rng.randrange(2, 60)
        note = (f"Order #{oid} came in on a Tuesday. It was placed by {rec['name']}, who is {rec['age']} years old and lives in "
                f"{rec['city']}, about {dist} km from our nearest depot. The order is for {rec['quantity']} {rec['item']}, "
                f"and the invoice total is {rec['total']:,.2f} EUR including shipping. A second contact, aged {rec['age'] + dist % 7 + 1}, "
                f"was listed but did not place the order.")
        out.append({"id": f"json{i}", "task": "json", "answer": rec,
                    "prompt": "Extract the buyer's details from this note as one JSON object with exactly the keys "
                              "name (string), age (integer), city (string), quantity (integer), item (string), total (number, "
                              "EUR, no thousands separator). Reply with the JSON object only.\n\n" + note})
    return out


CODE = [
    ("second_largest(xs)", "the second largest distinct value in the list xs, or None if there is none",
     ["second_largest([3,1,4,1,5,9,2,6])==6", "second_largest([7,7,7]) is None", "second_largest([-2,-5])==-5", "second_largest([])is None"]),
    ("run_lengths(s)", "a list of (char, count) pairs for the runs of equal characters in the string s",
     ["run_lengths('aaabcc')==[('a',3),('b',1),('c',2)]", "run_lengths('')==[]", "run_lengths('zz')==[('z',2)]"]),
    ("is_balanced(s)", "True if the brackets ()[]{} in s are balanced and properly nested (other characters ignored)",
     ["is_balanced('a(b[c]{d})')", "not is_balanced('(]')", "not is_balanced('((')", "is_balanced('')", "not is_balanced('}{')"]),
    ("rotate(xs, k)", "the list xs rotated right by k positions (k may be negative or larger than len(xs))",
     ["rotate([1,2,3,4,5],2)==[4,5,1,2,3]", "rotate([1,2,3],-1)==[2,3,1]", "rotate([],3)==[]", "rotate([1,2],5)==[2,1]"]),
    ("digit_root(n)", "the repeated digit sum of the non-negative integer n until one digit remains",
     ["digit_root(0)==0", "digit_root(38)==2", "digit_root(999999999999)==9", "digit_root(10)==1"]),
    ("merge_intervals(iv)", "the list of (start, end) intervals iv merged where they overlap or touch, sorted by start",
     ["merge_intervals([(1,3),(2,6),(8,10),(10,12)])==[(1,6),(8,12)]", "merge_intervals([])==[]", "merge_intervals([(5,6),(1,2)])==[(1,2),(5,6)]"]),
    ("count_words(s)", "a dict from each lowercase word (letters only, split on anything else) of s to its count",
     ["count_words('The cat, the HAT!')=={'the':2,'cat':1,'hat':1}", "count_words('')=={}", "count_words('a1a')=={'a':2}"]),
    ("to_roman(n)", "the Roman numeral string for 1 <= n <= 3999",
     ["to_roman(1994)=='MCMXCIV'", "to_roman(4)=='IV'", "to_roman(3999)=='MMMCMXCIX'", "to_roman(58)=='LVIII'"]),
    ("from_roman(s)", "the integer value of the Roman numeral string s",
     ["from_roman('MCMXCIV')==1994", "from_roman('IX')==9", "from_roman('MMMCMXCIX')==3999", "from_roman('LVIII')==58"]),
    ("flatten(x)", "a flat list of all non-list items in the arbitrarily nested list x, in order",
     ["flatten([1,[2,[3,[4]],5]])==[1,2,3,4,5]", "flatten([])==[]", "flatten([[],[[]]])==[]", "flatten(['a',['b']])==['a','b']"]),
    ("primes_upto(n)", "the sorted list of primes <= n",
     ["primes_upto(1)==[]", "primes_upto(2)==[2]", "primes_upto(30)==[2,3,5,7,11,13,17,19,23,29]"]),
    ("caesar(s, k)", "s with each ASCII letter shifted k places in the alphabet (case kept, wrapping, k may be negative); other characters unchanged",
     ["caesar('Hello, World!',3)=='Khoor, Zruog!'", "caesar('abc',-1)=='zab'", "caesar('XyZ',26)=='XyZ'"]),
    ("matrix_mult(a, b)", "the product of matrices a and b given as lists of rows",
     ["matrix_mult([[1,2],[3,4]],[[5,6],[7,8]])==[[19,22],[43,50]]", "matrix_mult([[2]],[[3]])==[[6]]", "matrix_mult([[1,2,3]],[[1],[2],[3]])==[[14]]"]),
    ("longest_common_prefix(ws)", "the longest common prefix of the list of strings ws ('' if ws is empty)",
     ["longest_common_prefix(['flower','flow','flight'])=='fl'", "longest_common_prefix([])==''", "longest_common_prefix(['a'])=='a'", "longest_common_prefix(['ab','cd'])==''"]),
    ("binary_search(xs, t)", "the index of t in the sorted list xs, or -1 if absent",
     ["binary_search([1,3,5,7,9],7)==3", "binary_search([1,3,5],4)==-1", "binary_search([],1)==-1", "binary_search([2],2)==0"]),
    ("chunk(xs, n)", "the list xs split into consecutive chunks of length n (the last may be shorter)",
     ["chunk([1,2,3,4,5],2)==[[1,2],[3,4],[5]]", "chunk([],3)==[]", "chunk([1,2,3],3)==[[1,2,3]]"]),
    ("anagram_groups(ws)", "the words of ws grouped into lists of anagrams; groups in order of first appearance, words in input order",
     ["anagram_groups(['eat','tea','tan','ate','nat','bat'])==[['eat','tea','ate'],['tan','nat'],['bat']]", "anagram_groups([])==[]"]),
    ("gcd_list(xs)", "the greatest common divisor of the non-empty list of positive integers xs",
     ["gcd_list([12,18,24])==6", "gcd_list([7])==7", "gcd_list([17,34,51])==17", "gcd_list([8,9])==1"]),
    ("snake_to_camel(s)", "the snake_case string s in lowerCamelCase",
     ["snake_to_camel('hello_big_world')=='helloBigWorld'", "snake_to_camel('x')=='x'", "snake_to_camel('a_b')=='aB'"]),
    ("moving_average(xs, k)", "the list of the means of each window of k consecutive values of xs (empty if k > len(xs))",
     ["moving_average([1,2,3,4],2)==[1.5,2.5,3.5]", "moving_average([1],2)==[]", "moving_average([2,4,6],3)==[4.0]"]),
    ("parse_kv(s)", "a dict from 'key=value' pairs separated by ';' in s (spaces around keys and values stripped, empty pairs skipped)",
     ["parse_kv('a=1; b = two ;;c=')=={'a':'1','b':'two','c':''}", "parse_kv('')=={}"]),
    ("spiral(m)", "the elements of the matrix m (list of rows) in clockwise spiral order from the top-left",
     ["spiral([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]", "spiral([])==[]", "spiral([[1,2],[3,4],[5,6]])==[1,2,4,6,5,3]"]),
    ("histogram(xs)", "a dict from each distinct value of xs to how often it occurs, keys in order of first appearance",
     ["list(histogram([3,1,3,2,1,3]).items())==[(3,3),(1,2),(2,1)]", "histogram([])=={}"]),
    ("valid_ipv4(s)", "True if s is a dotted-quad IPv4 address with each part 0-255 and no leading zeros (except '0' itself)",
     ["valid_ipv4('192.168.0.1')", "not valid_ipv4('256.1.1.1')", "not valid_ipv4('1.2.3')", "not valid_ipv4('01.2.3.4')", "valid_ipv4('0.0.0.0')", "not valid_ipv4('a.b.c.d')"]),
]


def code_items():
    return [{"id": f"code{i}", "task": "code", "answer": tests,
             "prompt": f"Write a Python function `{sig}` that returns {desc}. Use only the standard library. "
                       f"Reply with one ```python code block containing the function and nothing else."}
            for i, (sig, desc, tests) in enumerate(CODE)]


FREE = [
    "Explain how a hash map handles collisions, with a short example in C.",
    "Write a Rust function that parses a semantic version string like 1.2.3-rc.1 into a struct, with error handling.",
    "Summarise the causes of the 1929 stock market crash in one paragraph.",
    "A train leaves at 14:35 and travels 312 km at 78 km/h. When does it arrive? Show the steps.",
    "Write a haiku sequence of four stanzas about a lighthouse keeper.",
    "Give a SQL query that returns, per customer, the month with their highest total order value, from orders(customer_id, created_at, amount).",
    "What is the difference between TCP slow start and congestion avoidance?",
    "Prove that the square root of 2 is irrational.",
    "Write a bash script that finds the 10 largest files under a directory, skipping .git folders.",
    "Translate into French: 'The committee postponed its decision until the auditors finish their report next spring.'",
    "List five common mistakes when writing CUDA kernels and how to avoid each.",
    "Describe the plot of a short mystery story set on a night train, in about 150 words.",
    "Convert this to YAML: {\"service\": {\"name\": \"api\", \"replicas\": 3, \"ports\": [80, 443], \"env\": {\"LOG\": \"debug\"}}}",
    "Integrate x^2 * e^x dx step by step.",
    "Write a Python class implementing an LRU cache with get and put in O(1).",
    "Explain what a Kalman filter does, for a reader who knows basic probability.",
    "You have a tool get_weather(city) returning JSON. The user asks: should I take an umbrella in Bergen tomorrow? Write the tool call you would make, as JSON.",
    "Compare B-trees and LSM trees for a write-heavy workload.",
    "Write a regular expression that matches ISO 8601 dates (YYYY-MM-DD) and explain each part.",
    "What were the main achievements of the Abbasid caliphate's House of Wisdom?",
    "Solve for x: 3x^2 - 12x + 7 = 0. Give exact and decimal answers.",
    "Write a TypeScript function that debounces another function, with types.",
    "Draft a polite email declining a meeting invitation and proposing two alternative times.",
    "Explain the difference between a mutex and a semaphore with an analogy.",
]


def chat(tk, text):
    return [IM_START] + tk.encode("user\n" + text) + [IM_END] + tk.encode("\n") + [IM_START] + tk.encode("assistant\n") + [THINK, ENDTHINK]


def prep(tdir, out):
    sys.path.insert(0, str(ROOT / "bench/oracle"))
    import tok_ids
    tk = tok_ids.load(tdir)
    rng = random.Random(20261214)
    items = arith_items(rng) + json_items(rng) + code_items()
    for it in items:
        it["ids"] = chat(tk, it["prompt"])
        it["max_new"] = 48 if it["task"] == "arith" else 160 if it["task"] == "json" else 400
    for i, p in enumerate(FREE):
        items.append({"id": f"free{i}", "task": "free", "prompt": p, "ids": chat(tk, p), "max_new": 256})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for n in (32768, 98304):
        f = out / f"needle-{n}.tokens"
        depths = ",".join(f"{d:.3f}" for d in (0.03, 0.15, 0.27, 0.40, 0.52, 0.65, 0.78, 0.92))
        subprocess.run([sys.executable, str(ROOT / "bench/ctx/make_fixture.py"), tdir, str(f), str(n), "--needles", depths,
                        "--ask", "0", "--seed", "14"], check=True)
        ids = [int(x) for x in f.read_text().strip().split(",")]
        meta = json.loads(Path(str(f) + ".json").read_text())
        q0 = meta["needles"][0]["vault"]
        qtext = lambda v: f"\n\nQuestion: what is the access code for vault {v}? Answer: the access code for vault {v} is"
        tail = tk.encode(qtext(q0))
        assert ids[-len(tail):] == tail
        base = ids[:-len(tail)]
        for j, nd in enumerate(meta["needles"]):
            items.append({"id": f"needle{n // 1024}k-{j}", "task": f"needle{n // 1024}k", "answer": nd["code"],
                          "ids": base + tk.encode(qtext(nd["vault"])), "max_new": 8, "detok": True})
    (out / "items.json").write_text(json.dumps(items))
    # the detokeniser for run / score: id -> bytes (byte-level BPE of the vocab)
    vocab = json.loads((Path(tdir) / "vocab.json").read_text(encoding="utf-8"))
    (out / "vocab.json").write_text(json.dumps({v: k for k, v in vocab.items()}))
    print(f"{len(items)} items in {out}")


# ---------------------------------------------------------------- detokenise (GPT-2 byte-level)
def _byte_dec():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def detok(vocab, ids):
    bd = _byte_dec()
    out = bytearray()
    for i in ids:
        s = vocab.get(str(i), "")
        if s.startswith("<|") or s in ("<think>", "</think>"):
            continue
        out += bytes(bd.get(ch, 63) for ch in s)
    return out.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- run
def run(out, arm, exe, trunk, ple, envs):
    out = Path(out)
    items = json.loads((out / "items.json").read_text())
    env = dict(os.environ)
    env.update(WM_Q8_PLANES="1", WM_GRAPH="1")
    for kv in envs:
        k, v = kv.split("=", 1)
        env[k] = v
    ctx = 98304 + 1024
    # TASK_MAX_CTX: a smaller engine context (e.g. the exact arm: f32 KV does not fit 96K); longer items are skipped
    if os.environ.get("TASK_MAX_CTX"):
        ctx = int(os.environ["TASK_MAX_CTX"])
        items = [it for it in items if len(it["ids"]) + it["max_new"] <= ctx]
    p = subprocess.Popen([exe, "--serve", "--gpus", "0,1", "--max-context", str(ctx), trunk, ple], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1, env=env)

    def line():
        l = p.stdout.readline()
        if not l:
            sys.exit(f"{arm}: engine ended")
        return l.split()

    while line()[0] != "READY":
        pass
    res = out / f"{arm}.jsonl"
    with open(res, "w") as f:
        f.write(json.dumps({"arm": arm, "exe": exe, "env": envs}) + "\n")
        for it in items:
            p.stdin.write(f"GEN {it['max_new']} {','.join(map(str, it['ids']))}\n")
            p.stdin.flush()
            toks, done = [], None
            while True:
                w = line()
                if w[0] == "T":
                    toks.append(int(w[1]))
                elif w[0] == "ERR":
                    sys.exit(f"{arm} {it['id']}: {' '.join(w)}")
                elif w[0] == "DONE":
                    done = w
                    break
            f.write(json.dumps({"id": it["id"], "out": toks, "prompt_ms": float(done[3]), "dec_ms": float(done[4]),
                                "acc": int(done[6]), "drafted": int(done[7])}) + "\n")
            f.flush()
    p.stdin.close()
    p.wait()
    print(f"{arm}: {len(items)} items -> {res}")


# ---------------------------------------------------------------- score
def check_code(text, tests):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    src = m.group(1) if m else text
    prog = src + "\n\n" + "\n".join(f"assert {t}" for t in tests) + "\nprint('PASS')\n"
    with tempfile.TemporaryDirectory() as d:
        fp = Path(d) / "t.py"
        fp.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(fp)], cwd=d, capture_output=True, text=True, timeout=5)
            return r.stdout.strip().endswith("PASS")
        except subprocess.TimeoutExpired:
            return False


def check(it, text):
    t = it["task"]
    if t == "arith":
        m = re.findall(r"-?\d[\d,]*", text.replace(" ", ""))   # the final integer (some replies show the last step)
        return bool(m) and int(m[-1].replace(",", "")) == it["answer"]
    if t == "json":
        m = re.search(r"\{.*\}", text, re.S)
        try:
            o = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return False
        a = it["answer"]
        return isinstance(o, dict) and all(k in o for k in a) and all(
            (abs(float(o[k]) - a[k]) < 0.005 if k == "total" else str(o[k]).strip() == str(a[k])) for k in a
            if not isinstance(o[k], (list, dict)))
    if t == "code":
        return check_code(text, it["answer"])
    if t.startswith("needle"):
        m = re.search(r"\d{5}", text)
        return bool(m) and int(m.group(0)) == it["answer"]
    return None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def score(out, arms, ref, base):
    out = Path(out)
    items = {it["id"]: it for it in json.loads((out / "items.json").read_text())}
    vocab = json.loads((out / "vocab.json").read_text())
    res = {}
    for a in arms + [x for x in (ref, base) if x and x not in arms]:
        f = out / f"{a}.jsonl"
        if f.exists():
            rows = [json.loads(l) for l in f.read_text().splitlines()[1:]]
            res[a] = {r["id"]: r for r in rows}
    tasks = sorted({it["task"] for it in items.values()})
    ok = {a: {i: check(items[i], detok(vocab, r["out"])) for i, r in rr.items()} for a, rr in res.items()}
    print(f"{'arm':10}" + "".join(f"{t:>16}" for t in tasks if t != "free") + f"{'all':>16}" + "   free: same-as-ref  mean-prefix  tok-agree")
    for a in arms:
        if a not in res:
            continue
        s = f"{a:10}"
        tot = [0, 0]
        for t in tasks:
            if t == "free":
                continue
            v = [ok[a][i] for i in ok[a] if items[i]["task"] == t]
            tot[0] += sum(v)
            tot[1] += len(v)
            s += f"{sum(v):>9}/{len(v):<3}{100 * sum(v) / max(1, len(v)):3.0f}%"
        lo, hi = wilson(*tot)
        s += f"{tot[0]:>6}/{tot[1]} [{100 * lo:.0f},{100 * hi:.0f}]"
        if ref in res:
            same, pre, agree, n = 0, [], 0, 0
            for i, r in res[a].items():
                if not i.startswith("free") or i not in res[ref]:
                    continue
                x, y = r["out"], res[ref][i]["out"]
                k = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                same += x == y
                pre.append(k)
                agree += sum(u == v for u, v in zip(x, y))
                n += max(len(x), len(y))
            s += f"   {same:>2}/{len(pre)}  {sum(pre) / max(1, len(pre)):9.1f}  {agree / max(1, n):8.3f}"
        print(s)
    if base in ok:
        print(f"\npaired against {base} (items where the two disagree on correctness; McNemar exact two-sided p):")
        for a in arms:
            if a == base or a not in ok:
                continue
            b10 = sum(1 for i in ok[a] if ok[a][i] is True and ok[base].get(i) is False)
            b01 = sum(1 for i in ok[a] if ok[a][i] is False and ok[base].get(i) is True)
            n = b10 + b01
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b10, b01) + 1)) / 2 ** n) if n else 1.0
            print(f"  {a:10} right where {base} wrong: {b10:3}   wrong where {base} right: {b01:3}   p = {p:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], sys.argv[3])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:])
    elif cmd == "score":
        a = sys.argv[3].split(",")
        ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "exact"
        base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "int8"
        score(sys.argv[2], a, ref, base)
