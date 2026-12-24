#!/usr/bin/env python3
"""UR5K-7: a day's compactions replayed under other start and pacing rules: pace_replay.py <service journal, `journalctl -o short-iso`> [write t/s] [read t/s]

Each replayed compaction takes its memory length, kept messages, growth and the engine's yield per unit of share from a logged one. A model, not a measurement:
compare its first line with the logged figures before using the rest. SP: reply speed beside a job against none, by share (/metrics?requests=all, 24 Dec)."""
import datetime, random, re, statistics as st, sys
GEN, PF = (float(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 160), (3, 1900)))
SYS, START = 28900, 65536                        # system prompt and tools; the start mark in the log
SP = lambda s: .67 if s <= .3 else .49 if s <= .5 else .36
ev = []
for l in open(sys.argv[1]):
    m = re.match(r"(\S+) \S+ \S+ (.*)", l.rstrip())
    if m and "[seamless]" in l:
        try: ev.append((datetime.datetime.fromisoformat(m.group(1)).timestamp(), m.group(2)))
        except ValueError: pass
J, share, seen = {}, [(0, .25)], []
num = lambda p, x: int(re.search(p, x).group(1))
for t, x in ev:
    m = re.search(r"background share [\d.]+ -> ([\d.]+)(?: \(prompt (\d+))?", x)
    if m:
        share.append((t, float(m.group(1))))
        if m.group(2): seen.append((t, int(m.group(2))))
    m = re.search(r"#(\d+) (.*)", x)
    if not m: continue
    j, y = J.setdefault(int(m.group(1)), {"src": 0}), m.group(2)
    if y.startswith("planned"): j.update(plan=t, n0=num(r"prompt (\d+)", y))
    if "COMPACTING" in y: j.setdefault("start", t); j["src"] += num(r"from (\d+)", y)
    if "REBUILDING" in y: j.update(mem=num(r"memory (\d+)", y), wrote=t, base=num(r"\((\d+) tokens\)", y))
    if "DONE in" in y: j.update(done=t, after=num(r"about (\d+)", y))
    if "urgent at" in y: j["urgent"] = 1
D = [j for _, j in sorted(J.items()) if {"plan", "start", "wrote", "done"} <= j.keys()]
for j in D:
    T, p = j["done"] - j["start"], [(max(j["start"], t), s) for t, s in share if t < j["done"]]
    j["sh"] = sum(max(0, b - max(j["start"], a)) * s for (a, s), (b, _) in zip(p, p[1:] + [(j["done"], 0)])) / T
    j["eff"] = (j["src"] / PF + j["mem"] / GEN + j["after"] / PF) / (T * j["sh"])
    j["top"] = max([n for t, n in seen if j["plan"] < t <= j["done"]] + [j["n0"]])
    j["gd"] = (j["top"] - j["n0"]) / (j["done"] - j["plan"])
near = [b["n0"] - START for a, b in zip(D, D[1:]) if a["after"] < START - 3500 and b["n0"] >= START]
late = [b["n0"] - a["after"] for a, b in zip(D, D[1:]) if a["after"] >= START and 0 < b["n0"] - a["after"] < 40000]


def run(fixed, grow=0, cap=0, at=.7, urgent=110592, N=5000, seed=3):
    r = random.Random(seed); after = 60000.; reply = toks = under = lost = 0.; urg = secs = 0; sh = []; top = []; freed = []
    for _ in range(N):
        j = r.choice(D); g0 = max(3, j["gd"] / SP(j["sh"])); eff = max(.5, min(j["eff"], 4)); mem = j["mem"]; kept = j["base"] - mem - SYS
        if grow: n0 = max(START, min(after + grow, cap), after) + r.choice(near)
        else: n0 = START + r.choice(near) if after < START else after + r.choice(late or near)
        toks += n0 - after; reply += n0 - after; freed.append(n0)
        src, total = max(12000, n0 - SYS - kept + 6000), j["after"]
        n, read, wrote, back, t, s, bg, last = n0, 0., 0., 0., 0, .25, 0., -99
        while True:
            t += 1; g = g0 * SP(s); n += g; toks += g; under += g; reply += g0; w = s * eff; bg += s; sh.append(s)
            if read < src: read += w * PF
            elif wrote < mem: wrote += w * GEN
            else:
                back += w * PF
                if back >= total: break
                if n >= urgent: urg += 1; lost += total - back; break
            if t - last < 15 and s != .25: continue
            if fixed:
                did = (read + back) / PF + wrote / GEN
                need = ((src - read + 55000) / PF + max(0, 6144 - wrote) / GEN if wrote < mem else (total - back) / PF) / max(.25, did / bg if bg > 10 and did else 1)
            else:
                a, b = max(4096, wrote) / 70, (src if wrote < mem else j["base"]) / 1100; did = wrote / 70 if wrote < mem else a + back / 1100
                need = max(0, a + b - did) / max(.05, did / bg if bg > 10 and did else 1)
            left = max(10, (n0 + at * max(0, urgent - n0) - n) / max(1, (n - n0) / t if t > 60 else j["gd"]))
            new = round(min(.75, max(.25, need / left)) * 20) / 20
            if new != s: last, s = t, new
        after = total; freed[-1] -= after; top.append(n); secs += t
    return dict(time=(reply / 176 + lost / PF) / toks, count=N / toks * 1e6, under=under / toks, share=st.mean(sh), urgent=urg / N, wait=lost / max(1, urg) / PF, secs=secs / N, freed=st.median(freed),
                top=st.median(top), p95=sorted(top)[int(.95 * N)])


med = lambda k: st.median(j[k] for j in D)
print(f"LOGGED  {len(D)} compactions: {st.mean(j['done'] - j['plan'] for j in D):.0f} s each, share {st.mean(j['sh'] for j in D):.2f}, urgent {sum('urgent' in j for j in D) / len(D):.1%}, "
      f"freed {st.median(j['n0'] - j['after'] for j in D):.0f}, prompt at the end {med('top'):.0f}")
B = run(False)
print(f"REPLAY  the same rules: {B['secs']:.0f} s each, share {B['share']:.2f}, urgent {B['urgent']:.1%}, freed {B['freed']:.0f}, prompt at the end {B['top']:.0f}\n")
for name, a in (("pace fixed only", (True,)), ("+ 20480 later, 81920 at most", (True, 20480, 81920)), ("+ urgent mark 117964", (True, 20480, 81920, .7, 117964)),
                ("+ at most 90112", (True, 20480, 90112, .7, 117964))):
    v = run(*a)
    print(f"{name:30} time {v['time'] / B['time'] - 1:+5.1%}  compactions {v['count'] / B['count'] - 1:+4.0%}  tokens beside one {v['under']:3.0%}  share {v['share']:.2f}  urgent {v['urgent']:5.1%} "
          f"({v['wait']:.0f} s each)  prompt at the end {v['top']:.0f}, p95 {v['p95']:.0f}")
