#!/usr/bin/env python3
"""UR5K-9: what the Rust server does when compactions go wrong, with the simulated engine (no GPU).

    compaction_recovery_check.py --rust <strata-api> --prod <a Python installation, for its tokenizer> --work DIR"""
import argparse, json, os, pathlib, subprocess, sys, time, urllib.error, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--rust", required=True); ap.add_argument("--prod", required=True); ap.add_argument("--work", required=True); ap.add_argument("--port", type=int, default=8193); a = ap.parse_args()
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; SERVER = ROOT / "tools/seamless/server"
sys.path.insert(0, a.prod + "/terminal"); sys.path.insert(0, a.prod + "/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402
tdir = a.prod + "/pack/tokenizer"; vocab = json.load(open(tdir + "/vocab.json"))
tok = Tokenizer(sorted(vocab, key=vocab.get), open(tdir + "/merges.txt").read().splitlines(), json.load(open(tdir + "/token_type.json")), pre="qwen4"); enc = lambda t: tok.encode(t, parse_special=False)
GOOD = "## Objectives\n- run the archive\n## Standing instructions\n- {rule}\n## Pending actions\n- count shelf 9\n## Tool calls\n- none\n## Facts and numbers\n- locker 1 holds 48 items\n## Identifiers\n- order 4711\n## Decisions and lessons\n- use the long form"
RULE = "Never open door 7 without asking"
ON = {"STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": "2000", "STRATA_SEAMLESS_RETAIN": "600", "STRATA_SEAMLESS_MEMORY": "300", "STRATA_SEAMLESS_MIN_GAP_S": "0", "STRATA_SEAMLESS_MASK": "1500",
      "STRATA_SEAMLESS_PIN": "1", "STRATA_SEAMLESS_CURATE_EVERY": "5", "STRATA_SEAMLESS_PROMPT_FILE": str(SERVER / "seamless_memory_v2.md")}
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {what} {more}")


def talk(tag, n, size=600, after=None):
    first = after[-1]["content"] == "Go on." and len(after) if after else 0
    m = list(after) if after else [{"role": "system", "content": "You are an archive assistant."}, {"role": "user", "content": f"{RULE}. Survey {tag}."}]
    for i in range(first, first + n):
        m += [{"role": "assistant", "content": f"{tag}: I look at shelf {i}.", "tool_calls": [{"id": f"{tag}-{i}", "type": "function", "function": {"name": "look", "arguments": json.dumps({"shelf": i})}}]},
              {"role": "tool", "tool_call_id": f"{tag}-{i}", "content": (f"shelf {i} of {tag} holds {i * 13 % 97} crates; " * (size // 30 + 1))[:size]}]
    return m + [{"role": "assistant", "content": "Done so far."}, {"role": "user", "content": "Go on."}]


class Server:
    def __init__(self, name, **env):
        self.dir = f"{a.work}/{name}"; subprocess.run(["rm", "-rf", self.dir]); os.makedirs(self.dir + "/seamless"); self.env = env; print(f"[{name}]"); self.start()

    def start(self):
        json.dump([[ord("o"), ord("k"), 248046]], open(self.dir + "/script.json", "w")); open(self.dir + "/gens.log", "a").close()
        env = {**os.environ, **ON, **self.env, "STRATA_API_KEY": "test-only-key", "STRATA_API_TOKENIZER": tdir, "STRATA_SEAMLESS_DIR": self.dir + "/seamless", "MOCK_RECORD": self.dir + "/gens.log", "MOCK_SCRIPT": self.dir + "/script.json"}
        self.p = subprocess.Popen([a.rust, f"127.0.0.1:{a.port}", "mock", "--", "python3", str(HERE / "mock_jobs_engine.py"), "--serve", "--max-ctx", "147456"], env=env, stdout=open(self.dir + "/server.log", "a"), stderr=subprocess.STDOUT)
        for _ in range(60):
            try: return self.get("/health")
            except Exception: time.sleep(0.3)
        raise SystemExit("the server did not come up: " + self.dir + "/server.log")

    def stop(self): self.p.terminate(); self.p.wait(10)
    def get(self, path): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", headers={"Authorization": "Bearer test-only-key"}), timeout=30).read())

    def post(self, messages):
        r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps({"messages": messages, "max_tokens": 8, "reasoning_effort": "off"}).encode(), {"Content-Type": "application/json", "Authorization": "Bearer test-only-key", "X-Strata-Seamless": "1"})
        try: x = urllib.request.urlopen(r, timeout=180); return x.status, x.headers.get("X-Strata-Seamless") or ""
        except urllib.error.HTTPError as e: return e.code, e.read().decode()[:200]

    def idle(self):
        time.sleep(0.6)
        for _ in range(200):
            if self.get("/v1/seamless").get("job") is None: time.sleep(0.3); return
            time.sleep(0.2)
        raise SystemExit("the job did not end")

    def kinds(self): p = self.dir + "/seamless/journal.jsonl"; return [json.loads(l)["kind"] for l in open(p)] if os.path.exists(p) else []
    def records(self): return sorted(json.load(open(self.dir + "/seamless/records.json")), key=lambda r: r["k"])
    def gens(self): return sum(l.startswith("JOB ") and " gen " in l for l in open(self.dir + "/gens.log"))


good = [enc(GOOD.format(rule=RULE))]
s = Server("out-of-room", MOCK_MEMORY_BAD="99", STRATA_SEAMLESS_HOLD="0.02")
code, head = s.post(talk("alpha", 30)); mem = json.dumps(s.records()) if "emergency" in s.kinds() else ""
check("a request that waits for a compaction that fails is answered from an emergency memory", code == 200 and head.startswith("compacted"), f"({code} {head[:60]})")
check("the memory holds the user's words and the newest records, and says what it is", RULE in mem and "alpha-29" not in mem and "Not summarised" in mem and "shelf 2" in mem); check("counted in /v1/seamless", s.get("/v1/seamless").get("emergencies") == 1); s.stop()

s = Server("twice", MOCK_MEMORY_BAD="2", MOCK_MEMORIES=json.dumps(good)); t = talk("beta", 30)
s.post(t); s.idle(); one = s.kinds(); s.post(t + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "And?"}]); s.idle(); two = s.kinds()
check("with room left, the first failure is only a failure, the second in a row is not", one == ["failed"] and two == ["failed", "emergency", "done"], str(two))
s.post(talk("beta", 50, after=t)); s.idle(); m = s.records()[-1]["replacement"]; text = json.dumps(m)
check("the next compaction folds it into a normal memory", "order 4711" in text and "Not summarised" not in text, str(s.kinds()[-1])); s.stop()

cut = GOOD.format(rule=RULE).split("## Facts")[0] + "".join(f"- look at shelf {i}: {i * 13 % 97} crates [m{i}]\n" for i in range(200))
s = Server("cut", MOCK_MEMORIES=json.dumps([good[0], enc(cut)])); t = talk("gamma", 30); s.post(t); s.idle(); s.post(talk("gamma", 50, after=t)); s.idle(); text = json.dumps(s.records()[-1]["replacement"])
check("a memory cut at its limit keeps the sections it did not reach", s.kinds().count("done") == 2 and all(x in text for x in ("48 items", "order 4711", "use the long form", RULE)), str(s.kinds())); s.stop()

s = Server("edited", MOCK_MEMORIES=json.dumps(good)); t = talk("delta", 60, 16000); code, head = s.post(t); s.idle(); k = s.records()[-1]["k"]; g = s.gens()
more = t + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "And?"}]; edited = json.loads(json.dumps(more)); edited[5]["content"] = "[output dropped]"
code, head = s.post(edited); check("a history whose old tool results were edited keeps its memory", code == 200 and f"replaced={k}" in head and s.gens() == g, f"({head[:70]})")
code, head = s.post(edited + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "More?"}]); check("and so does the request after it", f"replaced={k}" in head)
code, head = s.post(talk("other", 60, 16000)); s.idle(); check("another conversation does not get that memory", s.gens() > g); s.stop()

s = Server("older-record", MOCK_MEMORIES=json.dumps(good)); t = talk("eps", 700, 1200); s.post(t); s.idle(); s.stop(); f = s.dir + "/seamless/records.json"; R = json.load(open(f)); k = max(r["k"] for r in R)
for r in R: r.pop("anchor", None)
json.dump(R, open(f, "w")); s.start(); g = s.gens(); t = json.loads(json.dumps(t)); t[5]["content"] = "[output dropped]"; code, head = s.post(t)
check("a record from before the anchors is found too", code == 200 and f"replaced={k}" in head and s.gens() == g, f"({code} {head[:70]})"); s.stop()
print("FAILED" if bad else "all passed"); sys.exit(bool(bad))
