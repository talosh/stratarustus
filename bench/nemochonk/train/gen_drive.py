#!/usr/bin/env python3
"""NM116: texts the model writes itself at the service's sampling (temperature 1), as training data for its drafter: gen_drive.py URL SECONDS SEED OUT.jsonl IDS.log
Agent-like sessions over public sources (Rust and Python standard libraries, public crates, this public repository), code and other questions, summaries, memories.
The tools only read and change copies in memory; nothing that the model writes is ever run. A line per conversation: its kind and how many requests the server had logged by then."""
import json, os, random, re, sys, time, urllib.request, urllib.error
U, SECONDS, SEED, OUT, IDS = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
R = random.Random(SEED); H = os.path.expanduser("~")
T0 = time.time()
def post(body):
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: return json.load(f)
# ---- public sources
RUST = H + "/.rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu/lib/rustlib/src/rust/library"
import glob
CR = [d for d in glob.glob(H + "/.cargo/registry/src/*/*") if os.path.isdir(d + "/src")]
REPO = "/nvme/stratarustus-nemo"
def tree(root, pats, most=60_000):
    o = {}
    for p in pats:
        for f in glob.glob(root + "/" + p, recursive=True):
            if os.path.isfile(f) and 600 < os.path.getsize(f) < most and "/target/" not in f and "/raw/" not in f: o[os.path.relpath(f, root)] = f
    return o
SPACES = []
for sub in ("alloc/src/collections", "alloc/src", "core/src/iter", "core/src/str", "core/src/slice", "core/src/num", "std/src/io", "std/src/net", "std/src/sync", "std/src/process", "std/src/collections/hash", "core/src/fmt", "std/src/thread"):
    t = tree(RUST + "/" + sub, ["**/*.rs"])
    if len(t) > 1: SPACES.append(("rust-std/" + sub, "Rust", t))
for d in CR:
    t = tree(d, ["src/**/*.rs", "Cargo.toml", "README.md", "tests/*.rs", "examples/*.rs"])
    if 3 <= len(t) <= 60: SPACES.append((os.path.basename(d), "Rust", t))
PY = "/usr/lib/python3.12"
for d in ("json", "http", "email", "asyncio", "concurrent/futures", "importlib", "logging", "unittest", "urllib", "xml/etree", "sqlite3", "multiprocessing", "collections", "tomllib", "wsgiref", "html", "curses", "ctypes", "zoneinfo", "re"):
    t = tree(PY + "/" + d, ["**/*.py"])
    if t: SPACES.append(("python-stdlib/" + d, "Python", t))
LONE = [f for f in glob.glob(PY + "/*.py") if 1500 < os.path.getsize(f) < 60_000]
for _ in range(25):
    k = R.sample(LONE, 6); SPACES.append(("scripts", "Python", {os.path.basename(f): f for f in k}))
for sub, pats, l in (("crates/strata-wm", ["src/*.rs", "Cargo.toml"], "Rust"), ("crates/wm-engine", ["src/**/*.rs", "examples/*.rs"], "Rust"), ("crates/wm-cuda", ["src/*.rs", "kernels/*", "build.rs"], "CUDA C++ and Rust"),
                     ("crates/strata-api", ["src/*.rs", "Cargo.toml"], "Rust"), ("bench/serve", ["*.py"], "Python"), ("bench/nemochonk", ["*.py", "*.sh", "*.cu"], "Python, Bash, CUDA"), ("docs", ["**/*.md"], "Markdown"), ("tools", ["**/*.py", "**/*.sh", "**/*.md"], "Python and Bash"), ("crates/chonk-cpu", ["src/*.rs"], "Rust")):
    t = tree(REPO + "/" + sub, pats)
    if t: SPACES += [("stratarustus/" + sub, l, t)] * 6
# ---- the agent's tools: copies in memory
def tool(name, desc, **props):
    req = [k for k, v in props.items() if not v.get("optional")]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {a: b for a, b in v.items() if a != "optional"} for k, v in props.items()}, "required": req}}}
S = lambda d, o=False: {"type": "string", "description": d, "optional": o}
I = lambda d, o=True: {"type": "integer", "description": d, "optional": o}
TOOLS = [tool("list_dir", "List the files of the workspace, or those below a directory", path=S("directory, '.' for all")),
         tool("read_file", "Read a text file. Lines are numbered.", path=S("file"), start=I("first line, from 1"), lines=I("how many lines, at most 400")),
         tool("grep", "Search the workspace with a regular expression", pattern=S("regular expression"), path=S("file or directory", True)),
         tool("edit_file", "Replace a piece of a file. old_text must occur exactly once.", path=S("file"), old_text=S("text to replace"), new_text=S("its replacement")),
         tool("write_file", "Write a whole file", path=S("file"), content=S("its content")),
         tool("run_tests", "Run the tests of the workspace", filter=S("only tests whose name contains this", True)),
         tool("update_plan", "Write down the steps of the task and their state", steps={"type": "array", "items": {"type": "string"}, "description": "steps, each beginning with done, now or next"})]
class Space:
    def __init__(s, files): s.paths = files; s.text = {}; s.changed = 0
    def get(s, p):
        p = os.path.normpath(p or ".")
        if p not in s.text:
            if p not in s.paths: return None
            s.text[p] = open(s.paths[p], errors="replace").read()
        return s.text[p]
    def call(s, name, a):
        try:
            if name == "list_dir":
                p = os.path.normpath(a.get("path") or "."); l = sorted(f for f in set(s.paths) | set(s.text) if p == "." or f.startswith(p + "/"))
                return "\n".join(l[:120]) + (f"\n... {len(l) - 120} more" if len(l) > 120 else "") if l else f"error: no such directory: {p}"
            if name == "read_file":
                t = s.get(a["path"])
                if t is None: return f"error: no such file: {a['path']}"
                l = t.split("\n"); b = max(int(a.get("start") or 1), 1); n = min(int(a.get("lines") or 200), 400)
                return "\n".join(f"{i:5}\t{x[:300]}" for i, x in enumerate(l[b - 1:b - 1 + n], b)) + (f"\n[{len(l)} lines in all]" if len(l) > b - 1 + n else "")
            if name == "grep":
                try: r = re.compile(a["pattern"])
                except re.error as e: return f"error: bad pattern: {e}"
                p = os.path.normpath(a.get("path") or "."); o = []
                for f in sorted(set(s.paths) | set(s.text)):
                    if p in (".", f) or f.startswith(p + "/"):
                        for i, x in enumerate(s.get(f).split("\n"), 1):
                            if len(x) < 2000 and r.search(x): o.append(f"{f}:{i}: {x.strip()[:200]}")
                            if len(o) >= 60: return "\n".join(o) + "\n... more matches"
                return "\n".join(o) or "no matches"
            if name == "edit_file":
                t = s.get(a["path"])
                if t is None: return f"error: no such file: {a['path']}"
                n = t.count(a["old_text"])
                if n != 1: return f"error: old_text occurs {n} times in {a['path']}"
                s.text[os.path.normpath(a["path"])] = t.replace(a["old_text"], a["new_text"]); s.changed += 1; return "ok: 1 replacement"
            if name == "write_file": s.text[os.path.normpath(a["path"])] = a["content"]; s.changed += 1; return f"ok: {len(a['content'])} characters written"
            if name == "run_tests":
                n = R.randint(3, 60)
                if s.changed and R.random() < .25: return f"running {n} tests\ntest result: FAILED. {n - 1} passed; 1 failed; 0 ignored\n\nfailures:\n    {(a.get('filter') or 'tests')}::{R.choice(['empty_input', 'round_trip', 'edge_cases', 'large_values', 'unicode'])}: assertion `left == right` failed\n  left: {R.randint(0, 9)}\n right: {R.randint(0, 9)}"
                return f"running {n} tests\ntest result: ok. {n} passed; 0 failed; 0 ignored; finished in {R.random() * 3:.2f}s"
            if name == "update_plan": return "ok"
            return f"error: no tool named {name}"
        except Exception as e: return f"error: {type(e).__name__}: {e}"
SYSTEMS = ["You are a careful software engineer working in a repository through tools. Read before you change anything. Keep changes small. Answer briefly when the work is done.",
           "You are a coding agent. Use the tools to look things up instead of guessing; quote file names and line numbers. When finished, give a short summary.",
           "You help a developer who works alone on a performance-critical project. Be direct, name trade-offs, no filler. Use the tools; never claim something that you have not checked.",
           "You are an assistant with access to a workspace. Think before you act, one step at a time, and report what you found."]
def names(t): return [m for m in re.findall(r"(?:fn|def|class|struct|impl|trait|enum)\s+([A-Za-z_][A-Za-z0-9_]{3,})", t)][:80]
def agent_task(name, lang, sp):
    f = R.choice(sorted(sp.paths)); t = sp.get(f); n = names(t) or ["main"]; a, b = R.choice(n), R.choice(n)
    return R.choice([
        f"In {f}, what does `{a}` do, who calls it and what happens on bad input? Look it up.",
        f"Add a short unit test for `{a}` in {f}, then run the tests.",
        f"I think there is an edge case that `{a}` ({f}) gets wrong. Check it and fix it if I am right.",
        f"Refactor `{a}` in {f} so that it is easier to read, without changing what it does. Run the tests afterwards.",
        f"How are `{a}` and `{b}` related? Give me an overview of {f} with line numbers.",
        f"Write documentation comments for the public items in {f} that have none yet. Start with the most important three.",
        f"Give me a review of {f}: bugs first, then speed, then style. Only things you are sure about.",
        f"Add an optional parameter to `{a}` in {f} that limits how much it processes, with the old behaviour as default.",
        f"Where in this workspace are errors swallowed? List file, line and what gets lost.",
        f"Explain the design of this workspace to a new colleague: the main types, how data flows, what surprised you.",
        f"Find the slowest-looking loop in {f} and make it faster. Explain why it is correct.",
        f"Write a new file notes/{R.choice(['design', 'overview', 'todo'])}.md that sums up {f} in at most 40 lines.",
        f"Rename `{a}` to something clearer across the workspace and tell me every place you changed.",
        f"Write a small command line example that uses `{a}`, in a new file, with argument parsing and error messages."])
LANGS = ["Python", "Rust", "C++", "C", "Go", "TypeScript", "JavaScript", "Bash", "SQL", "Java", "Kotlin", "Swift", "Haskell", "CUDA C++", "Lua", "R", "PowerShell"]
CODE = ["an LRU cache with a time limit per entry", "a tokenizer for arithmetic expressions and an evaluator", "a thread-safe bounded queue", "a function that merges overlapping intervals", "a CSV parser that handles quotes and line breaks in fields", "a rate limiter (token bucket)",
        "a program that finds duplicate files by content", "Dijkstra's algorithm with path reconstruction", "a retry helper with exponential backoff and jitter", "a small HTTP server with two routes", "a matrix multiplication that is friendly to caches", "a trie with prefix search", "a log file analyser that prints the ten slowest requests",
        "a diff of two lists by longest common subsequence", "a ring buffer", "a base64 encoder and decoder without libraries", "a scheduler for recurring jobs", "a parser for INI files with good error messages", "a Bloom filter", "an event emitter with typed events", "a parallel map with a fixed number of workers", "a Markdown to HTML converter for a small subset",
        "a function that formats durations for people", "a state machine for a vending machine", "a priority queue with decrease-key", "a consistent hashing ring", "a memory-mapped file reader that counts words", "a schema migration for a table of orders split into orders and order lines", "a query for the running total and the 7-day average per customer", "a streaming JSON parser",
        "a unit test suite for a date parser", "a function that checks whether a Sudoku grid is valid", "a backup script that keeps seven daily and four weekly copies", "a simple neural network layer with forward and backward pass", "a UTF-8 validator", "an async client that downloads many URLs with a limit on concurrency", "a big-integer addition and multiplication", "a text wrapper that respects words",
        "a plugin loader", "a checksum tool with progress output", "a radix sort for 32-bit integers", "a segment tree with lazy updates", "a k-means clustering", "a game of life on a torus", "a config loader that merges defaults, file and environment"]
CFORM = ["Write {c} in {l}.", "Write {c} in {l}, with tests.", "Show me {c} in {l} and explain the tricky parts.", "I need {c} in {l}. No external dependencies, please. Keep it under 80 lines.", "Write {c} in {l}. Then tell me how you would make it faster.", "Implement {c} in {l}; I care most about readability.", "Compare two ways to write {c} in {l} and recommend one."]
TOPIC = ["how vaccines work", "why the sky is blue", "the causes of the First World War", "how a mortgage works", "black holes", "how to start running", "the water cycle", "how compilers optimise loops", "the history of the printing press", "how to cook a good risotto", "why bridges have expansion joints", "supply and demand", "photosynthesis", "how GPS finds a position", "stoicism",
         "what inflation does to savings", "how to repair a bicycle tube", "the difference between TCP and UDP", "how memory caches work", "Bayes' theorem", "the French Revolution", "how to grow tomatoes on a balcony", "why airplanes fly", "how sleep affects memory", "the rules of chess openings", "public key cryptography", "how a transistor works", "the plot of Hamlet", "tides", "how to prepare for a job interview",
         "speculative decoding of language models", "mixture-of-experts models", "PCI Express", "NUMA machines", "why quantisation of neural networks works", "continuous integration", "how git stores commits", "coffee brewing", "learning a new language at 40", "the Roman road network", "how elections work in Germany", "carbon capture", "jazz harmony", "the immune system", "how to write a will", "renting against buying a home", "time zones", "volcanoes", "the ozone layer", "how to negotiate a salary"]
TFORM = ["Explain {t} to a curious twelve-year-old.", "Explain {t} in about 300 words.", "Give me a structured overview of {t} with headings and bullet points.", "What are the most common misconceptions about {t}?", "Write a short dialogue between a teacher and a student about {t}.", "Make a table that sums up {t}.", "I have an exam on {t} tomorrow. Ask me five questions, then give the answers.",
         "Write a blog post about {t}, friendly and precise.", "Give me a step-by-step plan about {t} for the next four weeks.", "Return a JSON object with the five key facts about {t}: fields fact, why_it_matters, confidence.", "Summarise {t} in three sentences, then in one."]
TONGUE = ["Russian", "German", "French", "Spanish", "Italian", "Portuguese", "Polish", "Ukrainian", "Dutch", "Japanese", "Chinese"]
ASK = {"Russian": "Ответь по-русски.", "German": "Antworte auf Deutsch.", "French": "Réponds en français.", "Spanish": "Responde en español.", "Italian": "Rispondi in italiano.", "Portuguese": "Responde em português.", "Polish": "Odpowiedz po polsku.", "Ukrainian": "Відповідай українською.", "Dutch": "Antwoord in het Nederlands.", "Japanese": "日本語で答えてください。", "Chinese": "请用中文回答。"}
OTHER = ["Write a short story (500 words) about {a} who finds {b}.", "Write a polite e-mail to {a} about {b}.", "Give me ten ideas for {b} that {a} would like.", "Write a poem about {b} from the point of view of {a}.", "Plan a weekend for {a}; it has to include {b}.", "Write a speech of two minutes that {a} gives about {b}."]
WHO = ["a lighthouse keeper", "a retired engineer", "my landlord", "a busy nurse", "a robot gardener", "a ten-year-old", "our team lead", "a detective who is afraid of dogs", "a violin maker", "the city council", "a night-shift baker", "two old friends"]
WHAT = ["an old letter", "a broken heating system", "a surprise party", "a lost key", "the last train", "a strange signal on the radio", "saving energy", "a garden on the roof", "a delayed delivery", "learning to swim", "a map with a mistake", "moving to another country"]
MATH = ["A train leaves at 9:40 and travels 270 km at {a} km/h, stopping {b} minutes on the way. When does it arrive?", "How many ways are there to seat {b} people in a row if two of them refuse to sit together?", "A tank fills in {a} minutes with one pipe and in {b} with another. How long with both, if a leak empties it in 200 minutes?", "Find all integer solutions of x^2 - y^2 = {a}.",
        "What is the probability of at least one six in {b} throws of a die? Show the steps.", "A loan of {a}000 euros at 4.2 % a year is paid back over {b} years in equal monthly payments. How large is a payment?", "Prove that the sum of the first n odd numbers is n^2, then compute it for n = {a}.", "Sort these numbers and give median, mean and standard deviation: {c}"]
def excerpt():
    n, l, fs = R.choice(SPACES); f = R.choice(sorted(fs)); t = open(fs[f], errors="replace").read().split("\n"); k = R.randint(30, 160); b = R.randrange(max(len(t) - k, 1))
    return f, l, "\n".join(t[b:b + k])
def one(kind):
    if kind == "code": return R.choice(CFORM).format(c=R.choice(CODE), l=R.choice(LANGS))
    if kind == "topic": q = R.choice(TFORM).format(t=R.choice(TOPIC)); return q
    if kind == "tongue": q = R.choice(TFORM).format(t=R.choice(TOPIC)); return q + " " + ASK[R.choice(TONGUE)]
    if kind == "other": return R.choice(OTHER).format(a=R.choice(WHO), b=R.choice(WHAT))
    if kind == "math": return R.choice(MATH).format(a=R.randint(12, 140), b=R.randint(4, 25), c=", ".join(str(R.randint(1, 500)) for _ in range(9)))
    f, l, x = excerpt()
    return R.choice(["Explain what this does, step by step:", "Find mistakes or risks in this:", "Rewrite this so that it is clearer, same behaviour:", "Write tests for this:", "Summarise this in five bullet points:", "Return a JSON list of the names defined here, each with a one-line description:", "Translate this into " + R.choice(LANGS) + ":", "Complete this in the same style where it stops:"]) + f"\n\n{f}\n```\n{x}\n```"
KINDS = [("agent", 34), ("code", 17), ("topic", 9), ("tongue", 8), ("other", 7), ("math", 6), ("excerpt", 15), ("memory", 4)]
MEM = open(REPO + "/tools/seamless/server/seamless_memory_v2.md").read(); LAST = []
FOLLOW = ["Thanks. Now do the same for the next most important place.", "Why this way and not simpler?", "Are you sure? Check it once more.", "Good. Sum up what you changed and why, for a commit message.", "What would you do next?", "Now explain it to someone who does not know the language.", "Can this fail when the input is empty or very large?", "Write that down in notes/result.md, please."]
made = 0; nc = 0; out = open(OUT, "a")
def count():
    try: return sum(1 for _ in open(IDS))
    except FileNotFoundError: return 0
def ask(msgs, tools, effort, most):
    global made
    b = {"model": "nemochonk", "messages": msgs, "max_tokens": most, "temperature": 1.0}
    if tools: b["tools"] = tools
    if effort: b["reasoning_effort"] = effort
    r = post(b); made += r["usage"]["completion_tokens"]; c = r["choices"][0]; return c["message"], c["finish_reason"]
while time.time() - T0 < SECONDS:
    kind = R.choices([k for k, _ in KINDS], [w for _, w in KINDS])[0]
    effort = R.choices([None, "low", "none", "max"], [50, 32, 10, 8])[0]; turns = 0
    if kind == "memory" and not LAST: continue
    try:
        if kind == "agent":
            name, lang, files = R.choice(SPACES); sp = Space(files)
            msgs = [{"role": "system", "content": R.choice(SYSTEMS) + f"\nWorkspace: {name} ({lang})."}, {"role": "user", "content": agent_task(name, lang, sp)}]; steps = R.randint(5, 14); follow = R.randint(0, 2)
            for _ in range(steps + 4):
                m, f = ask(msgs, TOOLS, effort, 2500); turns += 1
                msgs.append({k: m[k] for k in ("role", "content", "reasoning_content", "tool_calls") if m.get(k)})
                if f == "length": break
                if m.get("tool_calls"):
                    for c in m["tool_calls"]:
                        try: a = json.loads(c["function"]["arguments"] or "{}")
                        except ValueError: a = None
                        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": sp.call(c["function"]["name"], a) if isinstance(a, dict) else "error: arguments are not a JSON object"})
                    if turns == steps: msgs.append({"role": "user", "content": "Time is short: finish now and tell me where things stand."})
                    if turns > steps + 2 or sum(len(json.dumps(x)) for x in msgs) > 150_000: break
                elif follow and time.time() - T0 < SECONDS: follow -= 1; msgs.append({"role": "user", "content": R.choice(FOLLOW)})
                else: break
            LAST = msgs
        elif kind == "memory":
            h = "\n".join(f"[m{i}] {x['role']}: " + (x.get("content") or "")[:3000] + "".join(" CALL " + c["function"]["name"] + " " + c["function"]["arguments"][:1500] for c in x.get("tool_calls") or []) for i, x in enumerate(LAST))
            msgs = [{"role": "user", "content": MEM.replace("{history}", h[:90_000]).replace("{previous}", "").replace("{budget}", "1500")}]; ask(msgs, None, effort, 3000); turns = 1; LAST = []
        else:
            msgs = ([{"role": "system", "content": R.choice(["You are a helpful assistant.", "Answer precisely and briefly.", "You are a patient teacher."])}] if R.random() < .4 else []) + [{"role": "user", "content": one(kind)}]
            m, f = ask(msgs, None, effort, 2500); turns = 1
            if f == "stop" and R.random() < .3: msgs += [{k: m[k] for k in ("role", "content", "reasoning_content") if m.get(k)}, {"role": "user", "content": R.choice(FOLLOW[:7])}]; ask(msgs, None, effort, 2000); turns = 2
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, KeyError) as e:
        d = e.read().decode()[:200] if isinstance(e, urllib.error.HTTPError) else str(e); print("failed:", kind, d, flush=True)
        if not isinstance(e, urllib.error.HTTPError): time.sleep(3)
        if turns == 0: continue
    nc += 1; out.write(json.dumps({"kind": kind, "effort": effort, "turns": turns, "requests": count(), "messages": msgs}) + "\n"); out.flush()
    if nc % 10 == 0: print(f"{time.time() - T0:6.0f} s: {nc} conversations, {made} tokens written, {made / (time.time() - T0):.0f} t/s all in all", flush=True)
print(f"END {nc} conversations, {made} tokens in {time.time() - T0:.0f} s", flush=True)
