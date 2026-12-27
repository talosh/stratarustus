"""UR5K-34: how long the engine's threads wait for a processor, against the speed of the replies. Reads /proc and the server's metrics, asks the model nothing.
  cpu_wait.py record FILE HOURS            every 10 s a line: share of idle processors, cores the engine's threads used and waited for
  STRATA_API_KEY=.. cpu_wait.py replies FILE LOG [OUT]
                                           the replies the server still lists (500) by idle share, alone and beside a compaction; OUT: the numbers of each
LOG: journalctl -u <unit> -o short-unix, for the times of the compactions."""
import json, os, re, sys, time, urllib.request
ENGINE = "bin/strata-wm --serve"
BANDS = (0, .1, .15, .2, .25, .3, .35, 1.01)


def engine():
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if ENGINE in open(f"/proc/{p}/cmdline").read().replace("\0", " ") and open(f"/proc/{p}/comm").read().startswith("strata-wm"):
                return p
        except OSError:
            pass


def threads(p):
    d = {}
    for t in os.listdir(f"/proc/{p}/task"):
        try:
            d[t] = [int(x) / 1e9 for x in open(f"/proc/{p}/task/{t}/schedstat").read().split()[:2]]
        except OSError:
            pass
    return d


def record(out, hours, step=10):
    cpu = lambda: [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    p, end = engine(), time.time() + 3600 * hours
    a, c, t0 = threads(p), cpu(), time.time()
    while time.time() < end:
        time.sleep(step)
        try:
            b = threads(p)
        except (OSError, TypeError):
            p = engine()
            a, c, t0 = threads(p) if p else {}, cpu(), time.time()
            continue
        t1, k = time.time(), cpu()
        used = [y - x for x, y in zip(c, k)]
        run, wait = (sum(b[t][i] - a[t][i] for t in b if t in a) / (t1 - t0) for i in (0, 1))
        with open(out, "a") as f:
            f.write(json.dumps({"t": round(t1, 1), "T": round(t1 - t0, 2), "idle": round(used[3] / max(1, sum(used)), 3), "run": round(run, 3), "wait": round(wait, 3)}) + "\n")
        a, c, t0 = b, k, t1


def replies(samples, log, out=None):
    S = [json.loads(l) for l in open(samples)]
    q = urllib.request.Request(os.environ.get("STRATA_URL", "http://127.0.0.1:8080") + "/metrics?requests=all", headers={"Authorization": "Bearer " + os.environ["STRATA_API_KEY"]})
    at = {"planned": {}, "DONE": {}}
    for m in re.finditer(r"^(\d+\.\d+) .*#(\d+) (planned|DONE)", open(log).read(), re.M):
        at[m[3]][m[2]] = float(m[1])
    rows = []
    for r in json.load(urllib.request.urlopen(q, timeout=10))["requests"]:
        if r["output_tokens"] < 60 or r["decode_ms"] <= 0:
            continue
        a = r["time"] + (r["first_engine_token_s"] or 0)
        b = a + r["decode_ms"] / 1e3
        X = [(min(b, s["t"]) - max(a, s["t"] - s["T"]), s) for s in S if s["t"] > a and s["t"] - s["T"] < b]
        T = sum(w for w, _ in X)
        beside = sum(max(0, min(b, at["DONE"].get(n, 9e18)) - max(a, p)) for n, p in at["planned"].items()) / (b - a)
        if T < 0.7 * (b - a) or 0.1 < beside < 0.9:
            continue
        mean = lambda f: sum(w * f(s) for w, s in X) / T
        rows.append({"at": round(a), "beside": beside > .5, "idle": round(mean(lambda s: s["idle"]), 3), "wait": round(mean(lambda s: s["wait"] / max(1e-9, s["wait"] + s["run"])), 4),
                     "ms": round(r["decode_ms"]), "windows": r["output_tokens"] - r["drafts_accepted"], "tokens": r["output_tokens"], "prompt": r["prompt_tokens"]})
    for beside in (False, True):
        print("beside a compaction" if beside else "alone")
        for lo, hi in zip(BANDS, BANDS[1:]):
            X = [x for x in rows if x["beside"] == beside and lo <= x["idle"] < hi]
            if X:
                ms = sum(x["ms"] for x in X)
                print("  idle %2.0f-%3.0f %%: %3d replies, the threads wait %4.1f %% of the time they want, %5.1f ms a window, %5.1f t/s" % (
                    100 * lo, 100 * min(1, hi), len(X), 100 * sum(x["wait"] * x["ms"] for x in X) / ms, ms / sum(x["windows"] for x in X), 1e3 * sum(x["tokens"] for x in X) / ms))
    if out:
        json.dump(rows, open(out, "w"), separators=(",", ":"))


if __name__ == "__main__":
    {"record": lambda f, h: record(f, float(h)), "replies": replies}[sys.argv[1]](*sys.argv[2:])
