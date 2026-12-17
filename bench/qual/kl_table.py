#!/usr/bin/env python3
"""PP: precision table. For each config, against a reference config, over one or more fixtures (pooled and per fixture):
mean / p50 / p90 / p99 / max KL(ref || config), top-1 agreement, top-5 overlap, and the perplexity of the fixture's
actual next tokens under the config (and under the reference) on the scored positions.

usage: kl_table.py <root> <ref> <cfg,cfg,...> <fixture.tokens>... [--per-fixture]
Dumps are read from <root>/<fixture name>/<cfg>/logits.bin (bench/qual/kl_ctx.sh layout). Logits at position p
predict token p + 1 of the fixture."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oracle"))
from kl import logsm, read_logits


def stats(root, ref, cfg, fx):
    name = os.path.basename(fx)[: -len(".tokens")]
    toks = [int(x) for x in open(fx).read().replace("\n", ",").split(",") if x.strip()]
    r = read_logits(f"{root}/{name}/{ref}/logits.bin")
    o = read_logits(f"{root}/{name}/{cfg}/logits.bin")
    kl, t1, t5, nll_o, nll_r = [], [], [], [], []
    for p in sorted(set(r) & set(o)):
        a, b = r[p], o[p]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        la, lb = logsm(a), logsm(b)
        kl.append(float((np.exp(la) * (la - lb)).sum()))
        ta, tb = np.argsort(-a)[:5], np.argsort(-b)[:5]
        t1.append(ta[0] == tb[0])
        t5.append(len(set(ta) & set(tb)) / 5)
        if p + 1 < len(toks):
            nll_o.append(-lb[toks[p + 1]])
            nll_r.append(-la[toks[p + 1]])
    return name, np.array(kl), np.array(t1), np.array(t5), np.array(nll_o), np.array(nll_r)


def line(label, kl, t1, t5, no, nr):
    q = np.percentile(kl, [50, 90, 99]) if len(kl) else [0, 0, 0]
    return (f"{label:22s} n={len(kl):4d}  KL mean {kl.mean():.3e} p50 {q[0]:.2e} p90 {q[1]:.2e} p99 {q[2]:.2e} max {kl.max():.2e}"
            f"  top1 {100 * t1.mean():6.2f}%  top5 {100 * t5.mean():6.2f}%  ppl {np.exp(no.mean()):.4f} (ref {np.exp(nr.mean()):.4f})")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root, ref, cfgs, fxs = args[0], args[1], args[2].split(","), args[3:]
    per = "--per-fixture" in sys.argv
    print(f"reference: {ref}; fixtures: {' '.join(os.path.basename(f) for f in fxs)}")
    for c in cfgs:
        acc = [[], [], [], [], []]
        for fx in fxs:
            try:
                name, *v = stats(root, ref, c, fx)
            except FileNotFoundError:
                if per:
                    print(f"  {c}/{os.path.basename(fx)}: missing")
                continue
            for i in range(5):
                acc[i].append(v[i])
            if per:
                print("  " + line(f"{c} {name}", *v))
        if acc[0]:
            print(line(c, *[np.concatenate(a) for a in acc]))


if __name__ == "__main__":
    main()
