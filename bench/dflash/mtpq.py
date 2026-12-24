"""T110: would today's drafter be accepted more often if its drafts were drawn from a sharper or a narrower distribution? usage: mtpq.py <collect dir> [...]
Expected acceptance of slot i given the recorded prefix is sum over tokens of min(p, q'); prefixes are weighted by the chance that they were kept."""
import json, sys
import numpy as np
W = [json.loads(l) for d in sys.argv[1:] for l in open(d + '/windows.jsonl')]; W = [o for o in W if len(o.get('x', [])) == 7]
def cut(q, T, tp):
    v = q ** (1 / T); v /= v.sum()
    if tp < 1: o = np.argsort(-v); c = np.cumsum(v[o]) - v[o]; v[o[c >= tp]] = 0; v /= v.sum()
    return v
L = []
for o in W:
    reach = 1.0
    for i in range(7):
        q = o['q'][i]; p = dict(map(tuple, o['p'][i])); ids = [t for t, _ in q]; L.append((i, reach, np.array([v for _, v in q]), np.array([p.get(t, 0.0) for t in ids]))); x = o['x'][i]; reach *= min(1.0, p.get(x, 0) / max(dict(map(tuple, q)).get(x, 1e-9), 1e-9))
        if reach < 1e-3: break
base = None
for T, tp in [(1, 1), (.9, 1), (.8, 1), (.7, 1), (.6, 1), (1, .9), (1, .8), (.8, .9), (.7, .9), (1.1, 1), (1.25, 1)]:
    a = np.zeros(7); w = np.zeros(7)
    for i, r, q, p in L: a[i] += r * np.minimum(cut(q, T, tp), p).sum(); w[i] += r
    a /= w; t = 1 + np.cumprod(a).sum(); t3 = 1 + np.cumprod(a)[:3].sum(); base = base or (t, t3); print(f'T {T} top-p {tp}: per slot', ' '.join(f'{x:.3f}' for x in a), f'| 3 drafts {t3:.3f} ({100 * (t3 / base[1] - 1):+.1f}%), 7 drafts {t:.3f} ({100 * (t / base[0] - 1):+.1f}%)')
