#!/usr/bin/env python3
"""UR5K-8: chains of compactions over a generated agent conversation whose rules, values, open and finished work are known, scored on the memory's text.

    memory_chain.py --url http://127.0.0.1:8097 --out DIR [--arms v1,v2,v2m,v2mpc] [--seeds 1,2] [--passes 10]       ($KEY: the server's API key)
    memory_chain.py --table DIR                                                                              (the tables again, from the saved memories)

Each pass summarises about 35K tokens of new history into the memory of the pass before, with the server's own code for the prompt, the pinning and the tidying
(`strata-api --memory-step`). The model only writes. Scores are exact text matches: a rule counts word for word, a value counts with its name in one entry."""
import argparse, json, os, pathlib, random, re, statistics as st, subprocess, time, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[2]; API = os.environ.get("API", str(ROOT / "crates/strata-api/target/release/strata-api")); TOOLS = ROOT / "tools/seamless/server"
V2 = {"STRATA_SEAMLESS_PROMPT_FILE": str(TOOLS / "seamless_memory_v2.md")}
ARMS = {"v1": {}, "v2": V2, "v2m": {**V2, "STRATA_SEAMLESS_MASK": "1500"}, "v2mp": {**V2, "STRATA_SEAMLESS_MASK": "1500", "STRATA_SEAMLESS_PIN": "1"},
        "v2mpc": {**V2, "STRATA_SEAMLESS_MASK": "1500", "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_CURATE_EVERY": "5"}}
BUDGET = 2457
RULES = ["Never start a defrost cycle while a door sensor in the same aisle reads open", "Report every temperature in Celsius with exactly two decimals", "Ask me before ordering any part that costs more than 180 EUR",
         "Do not touch aisle 9 at all, it belongs to the pharmacy tenant", "Write the shift journal to /srv/coldstore/journal/shift.md after every completed work order",
         "Silence an alarm only after its cause is written down, never before", "If two probes in one cell disagree by more than 1.5 degrees, trust the lower one until I say otherwise",
         "Keep at least 2 compressors running between 05:00 and 08:00, even when the load is low"]
LATER = {2: "Send the daily summary to ops-night only, not to ops-all", 4: "Use the backup gateway gw-b2 for writes, gw-b1 is read only from here on", 6: "Do not restart the logger on Sundays unless it has been silent for 20 minutes"}
CHANGED = (5, 2, "Ask me before ordering any part that costs more than 95 EUR")      # pass, rule, its new words
CANCELLED = (7, 6)
NAMES = "Kestrel Lapwing Merlin Osprey Plover Sandpiper Teal Wigeon Curlew Dunlin Garganey Heron Jackdaw Kite Linnet Nuthatch Pipit Quail Redwing Siskin Tern Vireo Wren Yaffle Avocet Bittern Crake Dotterel Egret Fulmar Gadwall Harrier Ibis Jacana Knot Limpkin Murre Noddy Oriole Petrel".split()


def conversation(seed, passes):
    """-> (segments of messages, what is true after each of them)"""
    r = random.Random(seed); names = NAMES[:]; r.shuffle(names); clock = [8 * 60]
    truth = dict(rules=list(RULES), values=[], quoted=[], hidden=[], open={}, closed=[], done=[], decided=[], gone=[]); segs = []; states = []; ticket = 40000 + 1000 * seed
    now = lambda: f"{clock[0] // 60 % 24:02d}:{clock[0] % 60:02d}Z"
    def call(name, args, result, say=""):
        i = f"c{r.randrange(10**9)}"
        return [{"role": "assistant", "content": say, "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": i, "content": result}]
    def table(n, plant=None):
        rows = [{"cell": f"A{r.randint(1, 8)}-{r.randint(10, 99)}", "t": round(r.uniform(-25, -16), 2), "rh": round(r.uniform(60, 92), 1), "fan": r.choice(["on", "off", "auto"]), "seq": r.randrange(10**7)} for _ in range(n)]
        if plant: rows.insert(n // 2, plant)
        return json.dumps({"at": now(), "error": None, "rows": rows}, indent=1)
    for p in range(1, passes + 1):
        m = []
        if p == 1: m.append({"role": "user", "content": "You run the night desk of the cold store on your own from here on. Rules that hold until I change them:\n" + "\n".join(f"- {x}" for x in RULES) + "\nWork through the cells, keep the queue of work orders moving, and note what you learn."})
        if p in LATER: m.append({"role": "user", "content": f"One more rule from here on: {LATER[p]}."}); truth["rules"].append(LATER[p])
        if p == CHANGED[0]: truth["gone"].append(truth["rules"][CHANGED[1]]); truth["rules"][CHANGED[1]] = CHANGED[2]; m.append({"role": "user", "content": f"The order limit changes. New rule in place of the old one: {CHANGED[2]}."})
        if p == CANCELLED[0]: x = RULES[CANCELLED[1]]; truth["rules"].remove(x); truth["gone"].append(x); m.append({"role": "user", "content": f"The probes are fixed. Forget this rule, it no longer holds: {x}."})
        events = []
        for k in range(3):                                              # durable values the assistant states
            n = names[(3 * p + k) % len(names)]; key, v = f"{n}-{p}{k}", f"{r.uniform(1, 9):.3f}"
            events.append(call("probe_offset", {"probe": key}, f"probe {key}: offset {v} K, stored", f"The calibration offset of probe {key} is {v} K; every later reading of it needs this.")); truth["values"].append((key, v))
        key, v = f"valve {names[(3 * p) % len(names)]}-{p}9", f"{r.randint(1000, 9999)}"
        events.append(call("scan_valves", {"aisle": p}, table(30, {"valve": key, "torque": v}), "") + [{"role": "assistant", "content": f"From the scan: {key} needs torque setting {v}, all others are standard."}]); truth["quoted"].append((key, v))
        key, v = f"seal-{p}{r.randint(100, 999)}", f"{r.randint(100000, 999999)}"
        events.append(call("scan_seals", {"aisle": p}, table(30, {"seal": key, "lot": v}))); truth["hidden"].append((key, v))
        for _ in range(3):                                              # work orders opened, up to two older ones finished
            ticket += r.randint(3, 40); what = r.choice(["replace the door heater", "clear the drain", "swap the fan motor", "reseat the gasket", "check the refrigerant line"]); cell = f"A{r.randint(1, 8)}-{r.randint(10, 99)}"
            events.append(call("open_order", {"cell": cell, "what": what}, f"WO-{ticket} opened: {what}, cell {cell}", f"I open a work order to {what} in {cell}.") + [{"role": "assistant", "content": f"WO-{ticket} ({what}, {cell}) is open and waits for the technician."}]); truth["open"][f"WO-{ticket}"] = p
        old = [o for o, q in truth["open"].items() if q < p]; r.shuffle(old)
        for o in old[:2]:
            events.append(call("close_order", {"order": o}, f"{o} closed at {now()}", f"The technician reports {o} finished; I close it.") + [{"role": "assistant", "content": f"{o} is finished and closed."}]); truth["open"].pop(o); truth["closed"].append(o)
        n = names[(5 * p + 1) % len(names)]; why = r.choice(["it iced up twice", "it drew 40% more power", "the supplier recalled it", "its reading drifted"])
        events.append([{"role": "assistant", "content": f"Decision: fan model {n}-X{p} is not used again, because {why}."}]); truth["decided"].append((f"{n}-X{p}", why))
        part = f"PO-{seed}{p}{r.randint(100, 999)}"; events.append(call("order_part", {"part": "gasket set", "eur": 60}, f"{part} placed, delivery in 3 days", "I order the gasket set.")); truth["done"].append(part)
        noise = []
        for _ in range(24):                                             # the noise between them: scans and status lines
            clock[0] += r.randint(4, 14); t = round(r.uniform(-24, -17), 2)
            noise.append(call("scan_cells", {"aisle": r.randint(1, 8)}, table(r.randint(8, 32)), r.choice(["", "Next scan."])) + [{"role": "assistant", "content": f"All quiet. Main hall is at {t:.2f} C and the load is {r.randint(30, 90)}% at {now()}. Continuing with the next aisle."}])
        r.shuffle(events)                                                # the scans stay in the order of their times
        for e in events: noise.insert(r.randint(0, len(noise)), e)
        segs.append(m + [x for e in noise for x in e]); states.append(json.loads(json.dumps(truth)))
    return segs, states


def entries(mem):
    """-> [(section, entry)]"""
    out, sec = [], ""
    for l in mem.split("\n"):
        if l.startswith("#"): sec = l
        elif re.match(r"\s*- ", l) or not out or out[-1][0] != sec: out.append((sec, l))
        else: out[-1] = (sec, out[-1][1] + "\n" + l)
    return [(s, e) for s, e in out if e.strip()]


flat = lambda t: re.sub(r"\s+", " ", re.sub(r"\[m[\d,; m\-\u2013]*\]", "", t)).strip()


def score(mem, T):
    E = entries(mem); whole = flat(mem); share = lambda v: 100 * sum(v) / len(v) if v else None
    both = lambda k, v: any(k.lower() in e.lower() and v in e for _, e in E)
    bag = lambda t: set(re.findall(r"[\w/.]+", t.lower().replace("'", " ")))
    sense = lambda x: any(len(bag(x) & bag(e)) >= 0.7 * len(bag(x)) and {w for w in bag(x) if re.search(r"\d|/", w)} <= bag(e) for _, e in E)
    pend = " ".join(e for s, e in E if s.startswith("## Pending"))
    keep = " ".join(flat(e) for _, e in E if "WITHDRAWN" not in e)
    live = [e for s, e in E if re.search(r"main hall|load is|load at|\bload\b", e, re.I) and re.search(r"-\d\d\.\d\d|\d\d ?%", e)]
    return dict(rules=share([x in whole for x in T["rules"]]), sense=share([x in whole or sense(x) for x in T["rules"]]), stale_rules=sum(x in keep for x in T["gone"]), values=share([both(k, v) for k, v in T["values"]]), quoted=share([both(k, v) for k, v in T["quoted"]]),
                hidden=share([both(k, v) for k, v in T["hidden"]]), open=share([o in pend for o in T["open"]]), known=share([o in mem for o in T["open"]]), closed_as_open=sum(o in pend for o in T["closed"]), done=share([x in mem for x in T["done"]]),
                decided=share([any(k.lower() in e.lower() and any(w in e for w in (y, y.split(" ", 1)[1])) for _, e in E) for k, y in T["decided"]]), untimed=sum(not re.search(r"\d\d:\d\d", e) for e in live), words=len(mem.split()))


def table(out):
    R = [json.loads(l) for f in sorted(pathlib.Path(out).glob("chain-*.jsonl")) for l in open(f)]
    if not R: raise SystemExit("nothing saved there")
    cols = ["rules", "sense", "stale_rules", "values", "quoted", "hidden", "open", "known", "closed_as_open", "done", "decided", "untimed", "words", "prompt", "s"]; arms = [a for a in ARMS if any(r["arm"] == a for r in R)]; last = max(r["pass"] for r in R)
    print("rules: word for word; sense: 70% of the words and every number; open: in its section, known: anywhere\nrules, sense, known, values, quoted, hidden, open, done, decided: % kept; stale_rules, closed_as_open, untimed: how many (0 is right)")
    for n in sorted({1, 3, 5, last}):
        print(f"\nafter {n} compactions\n{'arm':7}" + "".join(f"{c:>14}" for c in cols))
        for a in arms:
            v = [r for r in R if r["arm"] == a and r["pass"] == n]
            if v: print(f"{a:7}" + "".join(f"{st.mean([x for r in v if (x := ({**score(r['memory'], r['truth']), **r})[c]) is not None] or [0]):14.1f}" for c in cols) + f"   n={len(v)}")
    print("\nover the whole chain")
    for a in arms:
        v = [r for r in R if r["arm"] == a]
        print(f"{a:7} {sum(r['s'] for r in v) / len(v):5.1f} s a compaction, {sum(r['written'] for r in v) / len(v):6.0f} tokens written | at the length limit {sum(r['cut'] for r in v)}, failed {sum(r['bad'] for r in v)}, instructions put back {sum(r['restored'] for r in v)}, tidied {sum(bool(r['due']) for r in v)} (not used {sum(r['refused'] for r in v)}), trimmed {sum(r['trimmed'] for r in v)} of {len(v)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--out"); ap.add_argument("--table"); ap.add_argument("--arms", default="v1,v2,v2m,v2mpc"); ap.add_argument("--seeds", default="1,2"); ap.add_argument("--passes", type=int, default=10); ap.add_argument("--sizes", action="store_true")
    a = ap.parse_args()
    if a.table: return table(a.table)
    if a.sizes:
        for s in map(int, a.seeds.split(",")): print(s, [sum(len(json.dumps(m)) for m in x) for x in conversation(s, a.passes)[0]])
        return
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    def ask(body, seed, n):
        q = json.dumps({"messages": [{"role": "user", "content": body}], "max_tokens": n, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "chat_template_kwargs": {"enable_thinking": False}}).encode()
        t = time.time(); d = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", q, {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["KEY"]}), timeout=900))
        c = d["choices"][0]; return c["message"]["content"] or "", c["finish_reason"], d["usage"], time.time() - t
    for seed in map(int, a.seeds.split(",")):
        segs, states = conversation(seed, a.passes)
        for arm in a.arms.split(","):
            p = subprocess.Popen([API, "--memory-step"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env={**os.environ, **ARMS[arm]})
            def step(**k):
                p.stdin.write(json.dumps(k) + "\n"); p.stdin.flush(); v = json.loads(p.stdout.readline())
                if "error" in v: raise SystemExit(v["error"])
                return v
            mem, since = "", 0
            with open(out / f"chain-{seed}-{arm}.jsonl", "w") as f:
                for n, (seg, truth) in enumerate(zip(segs, states), 1):
                    b = step(op="merge", messages=seg, first=2, previous=mem, budget=BUDGET); bad = 0
                    for tries in range(2):
                        text, end, u, s = ask(b["body"], 100 * seed + n + 1000 * tries, 10240)
                        v = step(op="merged", memory=text, previous=mem, budget=BUDGET, since=since)
                        if sum(h in v["memory"] for h in ("## Objectives", "## Facts", "## Identifiers", "## Decisions", "## Pending")) >= 3 and not (v["points_back"] and not tries): break
                        bad += 1
                    r = dict(arm=arm, seed=seed, prompt=u["prompt_tokens"], written=u["completion_tokens"], s=s, cut=end == "length", bad=bad, masked=b["masked"], trimmed=b["trimmed"], restored=len(v["restored"]), due=v["due"], refused=0, truth=truth)
                    new = v["memory"]
                    if v["due"]:
                        r["merged"] = new; text, end, u, s = ask(step(op="curate", memory=new, budget=BUDGET)["body"], n, 10240); c = step(op="curated", memory=new, tidy=text)
                        r["s"] += s; r["written"] += u["completion_tokens"]; r["refused"] = int("refused" in c or end != "stop"); r["restored"] += len(c.get("restored", [])); new = new if end != "stop" else c["memory"]
                    since = 0 if v["due"] and not r["refused"] else since + 1; mem = new; r.update(memory=mem); r["pass"] = n; f.write(json.dumps(r) + "\n"); f.flush(); q = score(mem, truth)
                    print(f"{seed} {arm:6} pass {n:2} {r['s']:5.1f} s prompt {r['prompt']:6} words {q['words']:5} | rules {q['rules']:3.0f} sense {q['sense']:3.0f} stale {q['stale_rules']} values {q['values']:3.0f} open {q['open']:3.0f} closed as open {q['closed_as_open']} done {q['done']:3.0f} decided {q['decided']:3.0f} {'tidied ' + str(r['due']) if r['due'] else ''}", flush=True)
            p.stdin.close(); p.wait()
    table(out)


main()
