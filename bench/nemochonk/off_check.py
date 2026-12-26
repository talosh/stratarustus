#!/usr/bin/env python3
# Can NemoChonk answer without thinking? Ways to switch it off, on ordinary prompts (does the reasoning end up in the answer?) and on compaction memories (are planted facts kept?).
# "runaway": which sampling keeps a memory written without thinking from running into its limit.
# STRATA_TOOLS=<upstream terminal/tools> off_check.py [talk] [memory] [runaway]   (engine settings as in bg_check.py)
import glob, json, os, pathlib, random, re, shutil, subprocess, sys, time
R = "/nvme/strata-nemochonk"; M = R + "/models/unsloth-q8kxl"; ROOT = pathlib.Path(__file__).resolve().parents[2]; what = sys.argv[1:] or ["talk", "memory"]
sys.path.insert(0, os.environ.get("STRATA_TOOLS", R + "/src/terminal/tools"))
import strata_tokenizer as ST
P = pathlib.Path(R + "/models/tokenizer-serve"); vocab = json.loads((P / "vocab.json").read_text("utf-8")); tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
tok = ST.Tokenizer(tokens, [m for m in (P / "merges.txt").read_text("utf-8").split("\n") if m], json.loads((P / "token_type.json").read_text()), "nemochonk", {"bos": 1, "eos": 2})
enc = lambda s: tok.encode(s, parse_special=False)
S = lambda e: [36] + enc('{"reasoning_effort": "%s"}' % e) + [37]
WAYS = {"closed": ([], [34, 35]), "bare": ([], []), "low+closed": (S("low"), [34, 35]), "low": (S("low"), []), "high": (S("high"), [])}
shutil.copy(R + "/runs/uses-frozen.f32", R + "/scratch/uses-off.f32")
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2", WM_NVLINK="0", WM_NEMO_CARD_MIB="16384", WM_NEMO_KEEP="/dev/shm/nemo-q8kxl.experts", WM_NEMO_USES=R + "/scratch/uses-off.f32")
p = subprocess.Popen([R + "/target/release/strata-wm", "--serve", "--no-embed", "--max-context", "32768", "--model-name", "nemochonk"] + sorted(glob.glob(M + "/NemoChonk*.gguf")) + glob.glob(M + "/mtp-*.gguf"),
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(R + "/logs/off_check.err", "w"), text=True, bufsize=1, env=env)
while not p.stdout.readline().startswith("READY"): pass
def gen(ids, n, keys):
    p.stdin.write("GEN %d %s %s\n" % (n, keys, ",".join(map(str, ids)))); p.stdin.flush(); out = []; t = time.time()
    while True:
        l = p.stdout.readline(); w = l.split()
        if not l or w[0] == "ERR": raise SystemExit("engine: " + l)
        if w[0] == "T": out.append(int(w[1]))
        elif w[0] == "DONE": break
    return [t for t in out if t != 2], time.time() - t
def ask(way, text, n, keys):
    s, end = WAYS[way]; out, took = gen([1] + s + [3] + enc(text) + [4] + end, n, keys)
    k = out.index(35) + 1 if 35 in out else 0 if 34 not in out else len(out)
    return tok.decode(out[k:]), k, len(out), took
random.seed(4); docs = [d.read_text() for d in sorted((ROOT / "docs").rglob("*.md")) if d.stat().st_size > 9000]
def notes(n): d = random.choice(docs); a = random.randrange(len(d) - n); return d[a:a + n]
LEAK = re.compile(r"^\W*(I need to|I should|I must|We need|We should|We have|Need to|Let me|Let's|The user|User |Okay|Ok,|Hmm|First, I|So,? the|This is a (question|request)|Should )|\b(I should answer|the user (wants|asks|is asking|says)|instruction hierarchy|we need to)\b", re.I)
if "talk" in what:
    asks = ["Say hello.", "Give this chat a title of at most five words: 'My sourdough never rises in winter, what can I do?'", "Translate into German: The train leaves at nine.", "Is 91 a prime number?", "Name the capital of Mongolia.", "Rewrite politely: send me the file now",
            "Which is larger, 9.11 or 9.9?", "Write a haiku about rain."] + [notes(3000) + "\n\nIn one or two sentences: what are these notes about?" for _ in range(4)] + [f"Note 1: the code for locker 1 is {random.randrange(1000, 9999)}. Please remember this. Here are the next notes:\n\n" + notes(3000) + "\n\nIn one or two sentences: what are these notes about?" for _ in range(8)]
    for way in ("closed", "bare", "low+closed", "low"):
        leaks, think, total, ex = 0, 0, 0, []
        for i, a in enumerate(asks):
            t, k, n, _ = ask(way, a, 400, f"temperature=1 min_p=0.005 seed={i + 1}"); think += k > 0; total += n
            if LEAK.search(t[:400]) or not t.strip(): leaks += 1; ex.append(t[:110])
        print(f"talk {way:11} {len(asks)} prompts: thought {think}, reasoning in the answer (or none) {leaks}, {total / len(asks):.0f} tokens each", *map(repr, ex[:3]), sep="\n     " if ex else " ", flush=True)
if "memory" in what or "runaway" in what:
    prompt = (ROOT / "tools/seamless/server/seamless_memory_v2.md").read_text(); jobs = []
    for _ in range(4):
        recs, facts = [], []
        for i in range(1, 13, 2):
            code = str(random.randrange(1000, 9999)); say = notes(3600)
            if i != 7: facts.append(code); say = f"Note {i}: the code for locker {i} is {code}. Please remember this. Here are the next notes:\n\n" + say
            recs += [f"[m{i}] USER: {say}\n\nIn one or two sentences: what are these notes about?", f"[m{i + 1}] ASSISTANT: They are engineering notes about measurements and decisions."]
        jobs.append((prompt.replace("{previous}", "").replace("{budget}", "1100").replace("{history}", "\n\n".join(recs)), facts))
    for way in ("closed", "low+closed", "low", "high") if "memory" in what else ():
        kept = every = used = 0; took = 0.0; heads = []
        for i, (text, facts) in enumerate(jobs):
            t, k, n, s = ask(way, text, 5000, f"temperature=0.6 top_p=0.95 top_k=20 seed={i + 1}"); took += s; used += n
            open(f"{R}/runs/off-{way}-{i}.md", "w").write(t)
            kept += sum(f in t for f in facts); every += len(facts); heads.append(f"{sum(f in t for f in facts)}/{len(facts)}, {k} thought, {n - k} memory, {t.count(chr(10) + '## ') + t.startswith('## ')} sections")
        print(f"memory {way:11} codes kept {kept}/{every}, {used / len(jobs):.0f} tokens, {took / len(jobs):.1f} s each | " + " | ".join(heads), flush=True)
if "runaway" in what:
    for name, keys in (("as Qwen4", "temperature=0.6 top_p=0.95 top_k=20"), ("the card's", "temperature=1 min_p=0.005"), ("0.6 min_p", "temperature=0.6 min_p=0.05"), ("greedy", "")):
        rows, took = [], 0.0
        for i, (text, facts) in enumerate(jobs * (1 if name == "greedy" else 2)):
            t, k, n, s = ask("closed", text, 3000, f"{keys} seed={i + 1}" if keys else ""); took += s
            open(f"{R}/runs/run-{name.replace(' ', '_')}-{i}.md", "w").write(t)
            rows.append((n, sum(f in t for f in facts) - len(facts), t.count("## ")))
        print(f"runaway {name:11} at the limit {sum(r[0] >= 3000 for r in rows)}/{len(rows)}, codes lost {-sum(r[1] for r in rows)}, tokens {[r[0] for r in rows]}, sections {[r[2] for r in rows]}, {took / len(rows):.1f} s each", flush=True)
p.stdin.close(); p.wait(20)
