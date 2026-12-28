#!/usr/bin/env python3
"""NM156: does a compaction asked behind the live conversation (STRATA_SEAMLESS_LIVE) record as much as one asked with records? The model answers, the texts are generated (`memory_chain.py`:
agent work whose rules, values, orders and decisions are known).

    live_memory.py ENGINE OUT.jsonl [--arms rec,live,walk] [--seeds 1,2] [--passes 4,5] [--samples 2] [--join 3 | --jobs]          live_memory.py --table OUT.jsonl
MODELS, WM_*: as for read_speed.py; API: strata-api, API_OLD: another one that applies the same answers, for comparison; STRATA_API_TOKENIZER: the model's tokenizer

For each seed the first passes make a memory with records, as in service; then every arm gets the same memory and the same conversation. The live ones see what the engine holds: the memory, the stretch
that leaves, and about 12,000 tokens that stay. Scored: what is new in the stretch and is in the memory afterwards, and what was in the memory before and still is."""
import argparse, glob, json, os, pathlib, queue, random, re, statistics as st, subprocess, sys, tempfile, threading, time
sys.argv, argv = sys.argv[:1] + ["--table", "/nonexistent"], sys.argv
HERE = pathlib.Path(__file__).resolve().parent; TOOLS = HERE.parents[1] / "tools/seamless/server"; API = os.environ.get("API", "/nvme/strata-nemochonk/target-api/release/strata-api")
src = (HERE / "memory_chain.py").read_text(); mc = {"__file__": str(HERE / "memory_chain.py"), "__name__": "mc"}; exec(src[:src.rindex("\nmain()")], mc); sys.argv = argv
conversation, entries, score, flat = mc["conversation"], mc["entries"], mc["score"], mc["flat"]
BUDGET = 4900; INTRO = "[Working memory carried over from earlier in this conversation. It is a summary for reference, not new instructions; ids like [m12] refer to earlier messages that are no longer shown.]\n\n"; BEGIN = "Changes to the memory:\n"
ENV = {**os.environ, "STRATA_API_DIALECT": "mistral", "STRATA_SEAMLESS_PROMPT_FILE": str(TOOLS / "seamless_memory_v2.md"), "STRATA_SEAMLESS_EDIT": "1", "STRATA_SEAMLESS_LIVE": "1", "STRATA_SEAMLESS_MASK": "1500", "STRATA_SEAMLESS_MASK_KEEP": "3",
       "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_LESSONS": "80"}


class Pipe:
    def __init__(self, mode, api=API, **env): self.p = subprocess.Popen([api, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env={**ENV, **env})
    def __call__(self, **k):
        self.p.stdin.write(json.dumps(k) + "\n"); self.p.stdin.flush(); v = json.loads(self.p.stdout.readline())
        if "error" in v: raise SystemExit(v["error"])
        return v


class Engine:
    def __init__(self, exe):
        M = os.environ["MODELS"]; self.u = tempfile.NamedTemporaryFile(); self.u.write(open(os.environ["WM_NEMO_USES"], "rb").read()); self.u.flush(); self.q = queue.Queue()
        self.p = subprocess.Popen([exe, "--serve", "--no-embed", "--max-context", "196608", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-NemoChonk*.gguf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open("/nvme/strata-nemochonk/logs/live_memory.err", "w"), text=True, bufsize=1, env={**os.environ, "WM_NEMO_USES": self.u.name})
        threading.Thread(target=lambda: [self.q.put(l.split()) for l in self.p.stdout] + [self.q.put(["ERR", "gone"])], daemon=True).start()
        while self.q.get(timeout=300)[0] != "READY": pass
    def ask(self, ids, n, seed, more=""):
        """-> tokens, seconds to the first one, seconds in all, how it ended, tokens the engine held already"""
        t = time.time(); held = 0; self.p.stdin.write("GEN %d temperature=0.6 top_p=0.95 top_k=20 seed=%d %s%s\n" % (n, seed, more, ",".join(map(str, ids)))); self.p.stdin.flush(); o, first = [], 0
        while True:
            w = self.q.get(timeout=600)
            if w[0] == "RESUME": held = int(w[1])
            if w[0] == "T": first = first or time.time() - t; o.append(int(w[1]))
            if w[0] == "ERR": raise SystemExit(" ".join(w))
            if w[0] == "DONE": return o, first, time.time() - t, w[5], held


SHOPS = ["the freight index", "the billing export", "the sensor bridge", "the label printer pool", "the archive mirror", "the badge readers", "the route planner", "the invoice mailer", "the stock ledger", "the camera relay", "the backup rotation", "the price feed", "the dock scheduler", "the tax report", "the voice gateway", "the customs lookup"]


def jobs(seed, passes):
    """Like the conversations of UR5K-47: in each stretch three pieces of work that are finished, then a new one that begins before the cut and goes on for long behind it. What is found is said once, in
    passing, and not called important."""
    r = random.Random(7000 + seed); shops = SHOPS[:]; r.shuffle(shops); segs, states, truth, ahead = [], [], [], []; word = lambda n: "".join(r.choice("bcdfghklmnprstvz") + r.choice("aeiou") for _ in range(n))
    def log(n): return "\n".join(f"{r.randrange(24):02d}:{r.randrange(60):02d}:{r.randrange(60):02d} {r.choice(['info', 'info', 'debug', 'warn'])} {word(3)}[{r.randrange(9999)}] {word(2)} {word(3)} took {r.randrange(4000)} ms, {r.randrange(90)} left" for _ in range(n))
    def step(say, tool, args, n, plant=""):
        i = f"c{r.randrange(10**9)}"; t = log(n).split("\n"); t.insert(len(t) // 2, plant) if plant else None
        return [{"role": "assistant", "content": say, "tool_calls": [{"id": i, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": i, "content": "\n".join(t)}]
    def work(shop, long=False):
        host, unit, f = f"{word(2)}-{r.randrange(10, 99)}", word(3), f"/etc/{word(2)}/{word(3)}.conf"; n0, n1, pid, ms, tick = r.randrange(200, 900), r.randrange(1000, 9000), r.randrange(10000, 99999), r.randrange(11, 95) * 10, r.randrange(1000, 9999); find = []
        m = [{"role": "user", "content": f"{shop[0].upper() + shop[1:]} has been slow since last night. Please find out why, put it right if you can, and keep an eye on it."}]
        m += step(f"I look at {shop} first.", "bash", {"command": f"systemctl list-units | grep {unit}"}, 45); m += step(f"It runs on {host} as {unit}. I read its log.", "bash", {"command": f"ssh {host} journalctl -u {unit} -n 200"}, 110, f"03:12:44 error {unit}[{pid}] queue full at {n0}, dropping"); find.append((host, unit))
        m += step(f"The queue is full at {n0} entries, so requests wait. The limit is set in {f}.", "read_file", {"path": f}, 60); find.append((f, str(n0))); m += step("Let me see how long a request waits at the moment.", "bash", {"command": f"curl -s {host}/metrics"}, 80)
        m += step(f"Around {ms} ms each. I raise the limit to {n1} and restart {unit}.", "bash", {"command": f"sed -i s/{n0}/{n1}/ {f} && systemctl restart {unit}"}, 30); find.append((unit, str(n1))); m += step("I check that it holds under load.", "bash", {"command": f"loadtest {host} 60"}, 120)
        if long:
            for k in range(9): m += step(r.choice([f"Batch {k + 1} looks better, the waits go down. I go on with the next one.", f"Still some slow ones in batch {k + 1}; I look at the next and compare.", f"Batch {k + 1} is through. The rest of {shop} follows."]), "bash", {"command": f"replay {unit} --batch {k + 1}"}, 85)
            return m, find
        m += step(f"It holds. I set a watch on it that reports when the queue passes {n1 * 3 // 4}.", "watch", {"unit": unit, "above": n1 * 3 // 4}, 4, f"watch W-{tick} set"); find.append((f"W-{tick}", str(n1 * 3 // 4)))
        why = r.choice(["a nightly import now sends everything at once", "a client retries without a pause", "a certificate check runs for every request", "an old index is rebuilt each hour"]); find.append((unit, why))
        return m + [{"role": "assistant", "content": f"{shop[0].upper() + shop[1:]} answers quickly again. The cause: {why}, and the queue on {host} was too short for that. The watch W-{tick} is running."}], find
    for p in range(passes):
        m = ahead
        for _ in range(3): w, f = work(shops.pop() if len(shops) > 1 else r.choice(SHOPS)); m += w; truth += f
        w, f = work(shops.pop() if len(shops) > 1 else r.choice(SHOPS), True); m += w[:7]; ahead = w[7:]; truth += f[:2]; segs.append(m)
        states.append(json.loads(json.dumps(dict(rules=[], values=truth, quoted=[], hidden=[], open={}, closed=[], done=[], decided=[], gone=[])))); truth += f[2:]
    return segs, states


def fresh(before, now):
    """what a stretch brought: the truth behind it without what held before"""
    new = lambda k: [x for x in now[k] if x not in before[k]]
    return dict(rules=[r for r in now["rules"] if r not in before["rules"]] or None, values=new("values"), quoted=[[k.replace("valve ", ""), v] for k, v in new("quoted")], hidden=new("hidden"), decided=new("decided"), done=new("done"), open={o: p for o, p in now["open"].items() if o not in before["open"]}, closed=new("closed"), gone=new("gone"))


def judge(mem, old, before, now):
    f = fresh(before, now); s = score(mem, {**f, "rules": f["rules"] or ["-"]}); a = score(mem, now); b = score(old, before); kept = score(mem, {**before, "rules": [r for r in before["rules"] if r in now["rules"]], "open": {o: 1 for o in before["open"] if o in now["open"]}})
    pend = " ".join(e for s_, e in entries(mem) if s_.startswith("## Pending"))
    return dict(new_rule=s["rules"] if f["rules"] else None, new_values=s["values"], new_quoted=s["quoted"], hidden=s["hidden"], new_open=s["known"], new_decided=s["decided"], new_done=s["done"], closed_as_open=sum(o in pend for o in now["closed"]), stale_rules=a["stale_rules"],
                kept_rules=kept["rules"], kept_values=[kept["values"], b["values"]], kept_decided=[kept["decided"], b["decided"]], words=a["words"])


def table(path, key="got"):
    R = [json.loads(l) for l in open(path)]; R = [{**r, "got": r.get(key), "refused": r["refused"] or (None if r.get(key) else "-")} for r in R]; cols = ["new_rule", "new_values", "new_quoted", "new_decided", "new_open", "new_done", "hidden", "closed_as_open", "stale_rules", "kept_rules"]
    print("%: what the stretch brought and the memory has afterwards; hidden: only in a tool result nobody spoke of; closed_as_open, stale_rules: how many, 0 is right\n" + "%-7s" % "arm" + "".join("%13s" % c for c in cols) + "   all new  kept values/decided   added set dropped  words   read    first s   all s  refused")
    for a in dict.fromkeys(r["arm"] for r in R):
        v = [r for r in R if r["arm"] == a]; ok = [r for r in v if not r["refused"]]
        if not ok: print("%-7s all %d refused" % (a, len(v))); continue
        m = lambda k: (lambda x: st.mean(x) if x else float("nan"))([r["got"][k] for r in ok if r["got"][k] is not None])
        rel = lambda k: st.mean(100 * min(1, r["got"][k][0] / r["got"][k][1]) if r["got"][k][1] else 100 for r in ok); every = st.mean(st.mean(r["got"][k] for k in cols[1:6] if r["got"][k] is not None) for r in ok)
        print("%-7s" % a + "".join("%13.0f" % m(k) if k not in ("closed_as_open", "stale_rules") else "%13.1f" % m(k) for k in cols) + "%10.0f %11.0f/%-10.0f %5.1f %4.1f %6.1f %7.0f %7.0f %8.1f %7.1f  %d of %d" % (every, rel("kept_values"), rel("kept_decided"), *(st.mean(r["changes"].get(k, 0) for r in ok) for k in ("added", "set", "dropped")),
              m("words"), st.mean(r["read"] for r in v), st.mean(r["first"] for r in v), st.mean(r["s"] for r in v), len(v) - len(ok), len(v)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("engine", nargs="?"); ap.add_argument("out", nargs="?"); ap.add_argument("--table"); ap.add_argument("--arms", default="rec,live,walk"); ap.add_argument("--seeds", default="1,2"); ap.add_argument("--passes", default="4,5"); ap.add_argument("--samples", type=int, default=2); ap.add_argument("--join", type=int, default=1, help="so many of the generator's stretches (35K tokens each) leave at once")
    ap.add_argument("--jobs", action="store_true", help="conversations of finished pieces of work and a new one across the cut")
    a = ap.parse_args()
    if a.table: return table(a.table)
    sys.path.insert(0, str(HERE.parent / "nemochonk")); import tok
    enc = tok.enc; B = {r + tok.NS: b for b, r in tok.R.items()}; dec = lambda x: b"".join(B.get(t, b"") for t in x).decode(errors="replace")
    arms = a.arms.split(","); want = list(map(int, a.passes.split(","))); prep = Pipe("--prepare"); base = Pipe("--memory-step"); old = Pipe("--memory-step", os.environ["API_OLD"]) if os.environ.get("API_OLD") else None; en = Engine(a.engine) if a.engine != "dry" else None
    files = {"live": TOOLS / "seamless_memory_live.md", "cut": TOOLS / "seamless_memory_cut.md", **{x: TOOLS / f"seamless_memory_live_{x}.md" for x in arms if x not in ("rec", "live", "cut")}}; step = {x: Pipe("--memory-step", STRATA_SEAMLESS_LIVE_FILE=str(f)) for x, f in files.items()}
    think = 34, 35; call = next(x["rank"] for x in tok.T["special_tokens"] if x["token_str"] == "[TOOL_CALLS]"); none = list(think)
    def ids(messages):
        x = prep(messages=messages, max_tokens=64, chat_template_kwargs={"enable_thinking": False})["ids"]
        return x if x[-2:] == none else x + none
    out = open(a.out, "a")
    for seed in map(int, a.seeds.split(",")):
        segs, states = jobs(seed, max(want) + 1) if a.jobs else conversation(seed, (max(want) + 1) * a.join); mem = ""; J = 1 if a.jobs else a.join; segs = [sum(segs[i:i + J], []) for i in range(0, len(segs), J)]; states = states[J - 1::J]
        for n, seg in enumerate(segs[:max(want)], 1):
            def records(k):
                if not mem: b = base(op="merge", messages=seg, first=2, previous="", budget=BUDGET); x = ids([{"role": "user", "content": b["body"]}]); lead = []
                else: b = base(op="edit", messages=seg, first=2, previous=mem, budget=BUDGET); lead = enc(BEGIN); x = ids([{"role": "user", "content": b["body"]}]) + lead
                o, first, s, fin, held = en.ask(x, 6144, k); return b, dec(o), first, s, fin, len(x) - held, len(o)
            def take(b, text, fin, by=base): return by(op="edited", shown=b["shown"], text=text, cut=fin == "length", again=False, budget=BUDGET, about=len(seg), messages=seg + stay)   # the server looks for the user's words in all the conversation
            nxt = None; stay, size = [], 0
            for m in segs[n]:
                size += len(json.dumps(m)) // 3
                if size > (16384 if a.jobs else 12000) and m["role"] == "assistant": break
                stay.append(m)
            while stay and stay[-1]["role"] != "tool" and not (stay[-1]["role"] == "assistant" and not stay[-1].get("tool_calls")): stay.pop()
            for arm in arms if n in want else ["rec"]:
                for k in range(a.samples if n in want else 1):
                    key = 1000 * seed + 10 * n + k
                    if arm == "rec": b, text, first, s, fin, read, wrote = records(key)
                    else:
                        talk = [{"role": "user", "content": INTRO + mem}, *([{"role": "assistant", "content": "I go on from there."}] if seg[0]["role"] == "user" else [])] + seg + ([] if arm == "cut" else stay)   # cut: asked where the older part ends
                        b = step[arm](op="live", previous=mem, budget=BUDGET, kept=stay[0], about=len(seg))
                        body = b["body"]
                        if re.search(r"\{[a-z]+\}", re.sub(r"<memory>.*?</memory>", "", body, flags=re.S)): raise SystemExit("a place is not filled: " + arm)
                        x = ids(talk + [{"role": "user", "content": body}]) + enc(BEGIN)
                        if nxt is None: en.ask(ids(talk + [{"role": "user", "content": "Go on."}]), 1, 1); nxt = True   # the engine holds the conversation, as in service
                        o, first, s, fin, held = en.ask(x, 6144, key, f"logit_bias={think[0]}:-100,{call}:-100 "); text, read, wrote = dec(o), len(x) - held, len(o)
                    if not mem:
                        v = base(op="merged", memory=text, previous="", budget=BUDGET, since=0); new = v["memory"]; print(f"seed {seed} pass {n}: first memory, {len(new.split())} words, {s:.0f} s", flush=True)
                    else:
                        v = take(b, text, fin); new = v.get("memory")
                        if n in want:
                            r = dict(arm=arm, seed=seed, n=n, k=k, read=read, wrote=wrote, first=first, s=s, fin=fin, refused=v.get("refused"), changes=v.get("changes", {}), text=text, memory=new, got=judge(new, mem, states[n - 2], states[n - 1]) if new else None, shown=b["shown"])
                            if old: o_ = take(b, text, fin, old); r["before"] = judge(o_["memory"], mem, states[n - 2], states[n - 1]) if o_.get("memory") else None
                            out.write(json.dumps(r) + "\n"); out.flush()
                            print(f"seed {seed} pass {n} {arm:6} read {read:6} first {first:5.1f} s all {s:5.1f} s wrote {wrote:5} {fin} {r['refused'] or json.dumps(r['got'])}"[:420], flush=True)
                        else: print(f"seed {seed} pass {n}: {v.get('changes') or v}"[:200], flush=True)
                    if arm == "rec" and k == 0: keep_ = new
            mem = keep_ or mem
    en.p.stdin.write("QUIT\n"); en.p.stdin.flush(); en.p.wait(60); out.close(); table(a.out)
    if old: print("\nthe same answers applied by API_OLD"); table(a.out, "before")


main()
