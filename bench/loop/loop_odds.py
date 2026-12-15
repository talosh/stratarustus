#!/usr/bin/env python3
"""Loop odds (EXPERIMENTS.md PP-19, PP-20): the chance of ending the thinking inside a replayed loop, per setting.

usage: loop_odds.py <fixtures dir> <dumps dir> --ref CFG [--configs A,B] [--fixtures F,G] [--per-sentence]
  dumps: <dumps>/<fixture>/<config>/logits.bin (oracle format: ref-forward, with or without --score-tail)

Fixtures (make_fixtures.py): a coding agent's turn after a context compaction whose thinking is the owner's loop, as
fixed text. A sentence end offers </think> twice: right after the period (row a; the template's own form, the only one
it trains) and after the blank line (row b). Logits at position p predict token p + 1.

The model's own odds (the --ref setting, PP-19): per sentence end, the chance that the live sampler draws </think> at
row a or row b. Live = production's thinking defaults (T 1, top-k 20, top-p 0.95) cut in the engine's order
(serve.rs dist_top: top-k, temperature, renormalise over the k, top-p). Also the chance of leaving anywhere along the
loop, the chance of never leaving from the onset on (by loop sentence 10, and to the end: once </think> falls below the
cut the loop cannot end, so this is the chance of getting caught), and the chance at the exit fixtures' exit points.

Each setting against the reference (PP-20; thresholds written in the ledger before the first run):
  exit   mean change in the log-odds of </think> over rows a and b (and the exit points) where the reference gives
         at least 1e-6, with a 95% bootstrap CI
  copy   mean change in log p of the token that continues the longest earlier repeat in the thinking (>= 4 tokens)
  cut    rows where the live sampler can draw </think> under one of the two only (lost: reference yes, setting no)
  KL     mean KL(ref || setting) and top-1 agreement over the thinking rows
  never leaving   the setting's chance of getting caught, next to the reference's (information, not part of the verdict)
Rows are not independent (neighbouring sentences, rows a and b): the CIs are narrower than a per-sentence bootstrap's.
Verdict: NO TILT (exit CI inside +-0.10 and copy CI inside +-0.05); TILTS TOWARD LOOPING (exit CI below -0.10 or copy CI
above +0.05); TILTS TOWARD LEAVING (exit CI above +0.10 or copy CI below -0.05, nothing toward looping); else UNCLEAR.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

EXIT_BAND, COPY_BAND, FLOOR, MIN_MATCH, MAX_MATCH = 0.10, 0.05, 1e-6, 4, 64
RULE_MEDIAN, RULE_ANYWHERE = 0.05, 0.50          # PP-19: the loop is the model's own below both


def read_logits(path):
    """oracle format (bench/oracle/kl.py): records of (magic, rows, vocab, pad, pos0) + rows x vocab f32"""
    b = Path(path).read_bytes()
    o, rows = 0, {}
    while o + 24 <= len(b):   # a cut-off last record is left out: its rows count as missing
        magic, t, nv = struct.unpack_from('<3i', b, o)
        assert magic == 0x53474F4C, f'{path}: bad magic at {o}'
        (pos0,) = struct.unpack_from('<q', b, o + 16)
        if o + 24 + t * nv * 4 > len(b):
            break
        a = np.frombuffer(b, dtype='<f4', count=t * nv, offset=o + 24).reshape(t, nv)
        for k in range(t):
            rows[pos0 + k] = a[k]
        o += 24 + t * nv * 4
    return rows


def logsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def live(x, s):
    """The engine's sampling set and probabilities (serve.rs top_dist / dist_top, no logit edits)."""
    k = min(max(int(s["top_k"]), 1), 64) if s["top_k"] > 0 else 64
    k = min(k, x.size)
    idx = np.argpartition(-x, k - 1)[:k]
    idx = sorted(idx.tolist(), key=lambda i: (-float(x[i]), i))
    v = np.array([float(x[i]) for i in idx])
    pr = np.exp((v - v[0]) / float(s["temperature"]))
    z = pr.sum()
    cut = len(pr)
    if s.get("min_p", 0) > 0:
        c2 = 1
        while c2 < len(pr) and pr[c2] >= s["min_p"]:
            c2 += 1
        cut = min(cut, c2)
    if s["top_p"] < 1.0:
        acc = 0.0
        for i in range(cut):
            acc += pr[i] / z
            if acc >= s["top_p"]:
                cut = i + 1
                break
    zc = pr[:cut].sum()
    return {idx[i]: pr[i] / zc for i in range(cut)}


def copy_target(ids, lo, r):
    """(target, length): the token after the most recent earlier occurrence of the longest suffix of ids[lo..r]
    (length >= MIN_MATCH), both occurrences inside ids[lo..r]; None when there is none."""
    best, at = 0, None
    for e in range(r - 1, lo - 1, -1):
        if ids[e] != ids[r]:
            continue
        m = 0
        while m < MAX_MATCH and e - m >= lo and ids[e - m] == ids[r - m]:
            m += 1
        if m > best:
            best, at = m, e
    return (ids[at + 1], best) if best >= MIN_MATCH else None


def logit(p):
    p = min(max(p, 1e-300), 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def ci(v, rng, n=4000):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


class Fixture:
    def __init__(self, fdir, name):
        self.meta = json.loads((fdir / f"{name}.json").read_text())
        self.ids = [int(x) for x in (fdir / f"{name}.tokens").read_text().split(",")]
        self.name, m = name, self.meta
        assert len(self.ids) == m["n"], f"{name}: {len(self.ids)} ids, the json says {m['n']}"
        self.exit = set(m["exit_ids"])
        self.t0 = m["think_start"]
        te = [j for j in range(self.t0, m["n"]) if self.ids[j] in self.exit]
        self.think_end = te[0] if te else m["n"] - 1        # rows r < think_end predict thinking tokens (or </think>)
        self.channels = []                                  # (label, row): rows where </think> could come
        for d in m["decisions"]:
            self.channels += [(d["label"] + " a", d["row_a"]), (d["label"] + " b", d["row_b"])]
        for e in m["exits"]:
            self.channels.append((e["label"], e["row_a"]))

    def rows(self):
        """the thinking rows: they predict tokens t0 .. think_end"""
        return range(self.t0 - 1, self.think_end)


class Probe:
    """per-row numbers for one setting on one fixture"""

    def __init__(self, fx, dump, s):
        self.raw, self.live, self.lp, self.bad, self.missing = {}, {}, {}, 0, 0
        need = set(r for _, r in fx.channels) | set(fx.rows())
        self.need = len(need)
        for r in need:
            x = dump.get(r)
            if x is None:
                self.missing += 1
                continue
            if not np.isfinite(x).all():
                self.bad += 1
                continue
            lp = logsm(x)
            self.lp[r] = lp
            self.raw[r] = float(sum(np.exp(lp[i]) for i in fx.exit))
            self.live[r] = sum(p for i, p in live(x, s).items() if i in fx.exit)

    def why(self):
        """'' when every row this fixture needs is there and finite"""
        return ", ".join(w for w in (f"{self.missing} of {self.need} rows missing" if self.missing else "",
                                     f"{self.bad} non-finite rows" if self.bad else "") if w)


def per_sentence(fx, pr, out):
    """one line per sentence end: </think> right after the period (row a) and after the blank line (row b)"""
    m = fx.meta
    text = {"plan": "(the plan paragraph)", "onset": "Let me write the file."}
    text.update({f"loop {k}": t for k, t in enumerate(m.get("loop_sentences", []))})
    out.append(f"{fx.name}, per sentence end: </think> live / raw, after the period | after the blank line")
    for d in m["decisions"]:
        a, b = d["row_a"], d["row_b"]
        if a in pr.live and b in pr.live:
            out.append(f"  {d['label']:<8} {text.get(d['label'], ''):<56} {100 * pr.live[a]:6.2f}% / {100 * pr.raw[a]:6.2f}%"
                       f" | {100 * pr.live[b]:6.2f}% / {100 * pr.raw[b]:6.2f}%")


def model_report(fx, pr, out):
    """PP-19: the reference's own chance of leaving"""
    m = fx.meta
    if m["exits"]:
        e = m["exits"][0]
        r = e["row_a"]
        where = "after 36 loop sentences" if fx.name.startswith("loopexit") else "after the plan"
        out.append(f"{fx.name}: </think> where the fixture leaves ({where}): live {100 * pr.live.get(r, np.nan):.2f}%, "
                   f"raw {100 * pr.raw.get(r, np.nan):.2f}%")
        return None
    per, onset = [], None
    for d in m["decisions"]:
        a, b = pr.live.get(d["row_a"]), pr.live.get(d["row_b"])
        if a is None or b is None:
            continue
        p = 1 - (1 - a) * (1 - b)
        if d["label"] == "onset":
            onset = (p, pr.raw.get(d["row_a"], np.nan))
        elif d["label"].startswith("loop"):
            per.append(p)
    if not per:
        out.append(f"{fx.name}: no rows")
        return None
    per = np.array(per)
    anywhere = 1 - np.prod(1 - per)
    out.append(f"{fx.name}: leaving after \"Let me write the file.\" (the plan's end): live {100 * onset[0]:.2f}% "
               f"(raw, right after the period {100 * onset[1]:.2f}%)" if onset else f"{fx.name}: (no onset row)")
    out.append(f"{fx.name}: inside the loop, per sentence end (live, row a or b): median {100 * np.median(per):.2f}%, "
               f"first ten {100 * per[:10].mean():.2f}%, last ten {100 * per[-10:].mean():.2f}%, max {100 * per.max():.2f}%; "
               f"leaving anywhere along the {per.size} sentences: {100 * anywhere:.1f}%")
    out.append(f"{fx.name}: never leaving from the onset on: by loop sentence 10 {pct(stuck(fx, pr, 10))}, "
               f"to the end {pct(stuck(fx, pr))}")
    return float(np.median(per)), float(anywhere)


def early(label):
    """the sentence ends that decide whether the loop starts: the plan, the onset, loop sentences 0-9"""
    w = label.split()
    return w[0] != "loop" or int(w[1]) < 10


def compare(fx, ref, cfg):
    """per-row changes of cfg against ref; split: the exit changes at early() sentence ends and at the others"""
    ex, cp, lost, gained, kls, top1, split = [], [], 0, 0, [], [], ([], [])
    for lab, r in fx.channels:
        if r not in ref.lp or r not in cfg.lp:
            continue
        if ref.raw[r] >= FLOOR:
            ex.append(logit(cfg.raw[r]) - logit(ref.raw[r]))
            split[0 if early(lab) else 1].append(ex[-1])
        lost += ref.live[r] > 0 and cfg.live[r] == 0
        gained += cfg.live[r] > 0 and ref.live[r] == 0
    for r in fx.rows():
        if r not in ref.lp or r not in cfg.lp:
            continue
        la, lb = ref.lp[r], cfg.lp[r]
        kls.append(float((np.exp(la) * (la - lb)).sum()))
        top1.append(int(np.argmax(la)) == int(np.argmax(lb)))
        t = copy_target(fx.ids, fx.t0, r)
        if t and np.exp(la[t[0]]) >= FLOOR:
            cp.append(float(lb[t[0]] - la[t[0]]))
    return ex, cp, lost, gained, kls, top1, split


def stuck(fx, pr, upto=None):
    """chance of never ending the thinking from the onset on (live sampler, rows a and b), through loop sentence
    upto - 1 (all when None): with the loop absorbing once </think> falls below the cut, this is the chance to get caught"""
    q = 1.0
    for d in fx.meta["decisions"]:
        lab = d["label"]
        if lab == "onset" or (lab.startswith("loop") and (upto is None or int(lab.split()[1]) < upto)):
            if d["row_a"] not in pr.live or d["row_b"] not in pr.live:
                return float("nan")
            q *= (1 - pr.live[d["row_a"]]) * (1 - pr.live[d["row_b"]])
    return q


def pct(x):
    return f"{100 * x:.3g}%"


def verdict(e, c):
    """e, c: (mean, lo, hi) of the exit and copy changes"""
    if e[2] < -EXIT_BAND or c[1] > COPY_BAND:
        return "TILTS TOWARD LOOPING"
    inside = -EXIT_BAND <= e[1] and e[2] <= EXIT_BAND and -COPY_BAND <= c[1] and c[2] <= COPY_BAND
    if inside:
        return "NO TILT"
    if e[1] > EXIT_BAND or c[2] < -COPY_BAND:
        return "TILTS TOWARD LEAVING"
    return "UNCLEAR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures")
    ap.add_argument("dumps")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--configs", default="")
    ap.add_argument("--fixtures", dest="names", default="")
    ap.add_argument("--per-sentence", action="store_true")
    a = ap.parse_args()
    fdir, ddir = Path(a.fixtures), Path(a.dumps)
    names = [n for n in a.names.split(",") if n] or sorted(p.stem for p in fdir.glob("*.json"))
    cfgs = [c for c in a.configs.split(",") if c and c != a.ref]
    rng = np.random.default_rng(20261215)
    out = [f"loop odds: reference {a.ref}; dumps {ddir}"]
    have = [n for n in names if (ddir / n / a.ref / "logits.bin").is_file()]
    out.append(f"fixtures with a reference dump: {' '.join(have) or 'none'}"
               + (f"; without: {' '.join(sorted(set(names) - set(have)))}" if set(names) - set(have) else ""))
    fx = {n: Fixture(fdir, n) for n in have}
    s = next(iter(fx.values())).meta["sampling"] if fx else None
    if s:
        out.append(f"live sampler: T {s['temperature']:g}, top-k {s['top_k']}, top-p {s['top_p']:g}, min-p {s['min_p']:g}")
    out.append(f"== the model's own chance of ending its thinking ({a.ref})")
    refp, rule = {}, None
    for n in list(have):
        refp[n] = Probe(fx[n], read_logits(ddir / n / a.ref / "logits.bin"), s)
        if refp[n].why():
            out.append(f"{n}: the reference dump is incomplete ({refp[n].why()}): left out")
            have.remove(n)
            continue
        r = model_report(fx[n], refp[n], out)
        if a.per_sentence and not fx[n].meta["exits"]:
            per_sentence(fx[n], refp[n], out)
        if n == "loop-s" and r:
            rule = r
    if rule:
        own = rule[0] < RULE_MEDIAN and rule[1] < RULE_ANYWHERE
        out.append(f">>> model ({a.ref}): " + ("the loop is the model's own" if own else "the model leaves the loop at this arithmetic")
                   + f" (loop-s: median per sentence end {100 * rule[0]:.2f}% vs {100 * RULE_MEDIAN:g}%, leaving anywhere "
                   f"{100 * rule[1]:.1f}% vs {100 * RULE_ANYWHERE:g}%)")
    if cfgs:
        out.append(f"== settings against {a.ref}")
        out.append(f"{'setting':<10} {'fixture':<11} {'exit rows':>9} {'exit':>8} {'copy rows':>9} {'copy':>8} "
                   f"{'cut lost/gained':>15} {'KL mean':>9} {'top-1':>7}  never leaving by loop 10 / end (ref)")
    for c in cfgs:
        E, C, L, G, broken = [], [], 0, 0, []
        missing = sorted(set(names) - set(have))   # no reference dump: not compared
        for n in have:
            f = ddir / n / c / "logits.bin"
            if not f.is_file():
                missing.append(n)
                continue
            pr = Probe(fx[n], read_logits(f), s)
            if pr.why():
                broken.append(f"{n} ({pr.why()})")
                out.append(f"{c:<10} {n:<11} INCOMPLETE: {pr.why()}")
                continue
            ex, cp, lo, ga, kls, t1, (exe, deep) = compare(fx[n], refp[n], pr)
            E += ex; C += cp; L += lo; G += ga
            esc = (f"{pct(stuck(fx[n], pr, 10))} / {pct(stuck(fx[n], pr))} "
                   f"({pct(stuck(fx[n], refp[n], 10))} / {pct(stuck(fx[n], refp[n]))})" if not fx[n].meta["exits"] else "-")
            out.append(f"{c:<10} {n:<11} {len(ex):>9} {np.mean(ex) if ex else float('nan'):>+8.3f} {len(cp):>9} "
                       f"{np.mean(cp) if cp else float('nan'):>+8.3f} {f'{lo}/{ga}':>15} "
                       f"{np.mean(kls) if kls else float('nan'):>9.2e} {100 * np.mean(t1) if t1 else float('nan'):>6.2f}%  {esc}")
            if exe and deep:
                out.append(f"{'':<10} {'':<11} exit change at the plan, the onset and loop 0-9: {np.mean(exe):+.3f} "
                           f"({len(exe)} rows); from loop 10 on: {np.mean(deep):+.3f} ({len(deep)} rows)")
        miss = f"; missing: {' '.join(missing)}" if missing else ""
        notes = miss + (f"; INCOMPLETE: {', '.join(broken)}" if broken else "")
        if not E:
            out.append(f">>> {c}: " + (f"INCOMPLETE ({', '.join(broken)}{miss})" if broken else "NOT RUN (no dumps)"))
            continue
        e, cc = ci(E, rng), ci(C, rng)
        out.append(f">>> {c}: {verdict(e, cc)} (exit {e[0]:+.3f}, 95% CI {e[1]:+.3f}..{e[2]:+.3f}, {len(E)} rows, band "
                   f"+-{EXIT_BAND:g}; copy {cc[0]:+.3f}, CI {cc[1]:+.3f}..{cc[2]:+.3f}, {len(C)} rows, band +-{COPY_BAND:g}; "
                   f"cut {L} lost / {G} gained{notes})")
    print("\n".join(out))


if __name__ == "__main__":
    main()
