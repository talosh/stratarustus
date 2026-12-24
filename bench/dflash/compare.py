#!/usr/bin/env python3
"""T109: tokens per window and tokens per second, MTP against DFlash2, on the same recorded replies. usage: compare.py <collect dir> <rowcost.json> <mtp|full> [pass ms ...]"""
import json, sys, collections
import numpy as np
dr, cf, mode = sys.argv[1], sys.argv[2], sys.argv[3]; passes = [float(x) for x in sys.argv[4:]] or [0.5, 0.7, 0.9]
cost = {int(k): v[0] for k, v in json.load(open(cf)).items()}   # ms of a window with n MTP drafts, drafter passes included
MTP_PASS = 0.5
R = {(r['wl'], r['seed']): r['reply'] for r in json.load(open(dr + '/replies.json'))}; W = collections.OrderedDict(); cur = None
for l in open(dr + '/windows.jsonl'):
    o = json.loads(l)
    if 'wl' in o: cur = (o['wl'], o['seed']); W[cur] = []; continue
    W[cur].append(o)
Z = dict(np.load(dr + f'/dflash-{mode}.npz')); off = np.cumsum([0, *Z['n']]); DF = {}
for i, (w, s) in enumerate(zip(Z['wl'], Z['seed'])):
    a, b = off[i], off[i + 1]; DF[(str(w), int(s))] = {int(t): (Z['ids'][a + j], Z['sc'][a + j]) for j, t in enumerate(Z['at'][a:b])}
def soft(x): x = np.exp(x - x.max()); return x / x.sum()
rows = []; bad = 0
for key, ws in W.items():
    y = R[key]; P = {}; starts = []; s = 1   # y[0] comes from the prompt
    for o in ws:
        if s >= len(y): break
        k = 0
        while k < len(o['x']) and s + k < len(y) and o['x'][k] == y[s + k]: k += 1
        for j in range(min(k + 1, len(o['p']))):
            if s + j < len(y): P[s + j] = dict(map(tuple, o['p'][j]))
        if s + k < len(y) and y[s + k] not in P.get(s + k, {}): bad += 1
        starts.append((s, o)); s += k + 1
    for s, o in starts:
        if len(o['x']) < 7 or s + 7 >= len(y) or s - 1 not in DF[key] or any(s + j not in P for j in range(7)): continue
        # MTP: along its own drafts
        a = 1.0; am = []
        for j in range(7):
            x = o['x'][j]; pj, qj = dict(map(tuple, o['p'][j])), dict(map(tuple, o['q'][j])); a *= min(1.0, pj.get(x, 0.0) / max(qj.get(x, 1e-9), 1e-9)); am.append(a)
        # DFlash2: along the reply
        ids, sc = DF[key][s - 1]; a = 1.0; ad = []; cond = []; feat = []; prev = 0; alive = True
        for j in range(7):
            t = y[s + j]; q = soft(sc[j][prev]); h = np.nonzero(ids[j] == t)[0]
            r = min(1.0, float(q[h[0]]) / max(P[s + j].get(t, 1e-9), 1e-9)) if len(h) and alive else 0.0
            cond.append(r if alive else np.nan); feat.append(float(q.max())); a *= r; ad.append(a)
            if len(h): prev = int(h[0])
            else: alive = False; prev = 0
        # what the drafter itself would see: a path drawn from q; its confidences decide how many rows are verified
        rng = np.random.default_rng(hash(key) % 2**31 + s); prev = 0; cf_ = []
        for j in range(7): q = soft(sc[j][prev]); prev = int(rng.choice(16, p=q)); cf_.append((float(q.max()), float(q[prev])))
        rows.append(dict(wl=key[0], am=am, ad=ad, cm=o['c'], feat=feat, cond=cond, cf=cf_))
print(len(rows), 'windows;', bad, 'emitted tokens outside the recorded p')
wl = sorted({r['wl'] for r in rows}); print('tokens per window with all 7 drafts verified'); 
for w in [*wl, None]:
    r = [x for x in rows if w in (None, x['wl'])]; print(f"  {w or 'all':8} {len(r):5}  MTP {1 + np.mean([sum(x['am']) for x in r]):.3f}   DFlash2 {1 + np.mean([sum(x['ad']) for x in r]):.3f}   by slot MTP", ' '.join(f"{np.mean([x['am'][j] for x in r]):.2f}" for j in range(7)), ' DFlash2', ' '.join(f"{np.mean([x['ad'][j] for x in r]):.2f}" for j in range(7)))
row1 = cost[0] if 0 in cost else cost[1] - (cost[2] - cost[1]); step = np.polyfit(sorted(cost), [cost[k] for k in sorted(cost)], 1)[0]; print(f'window: {row1:.2f} ms with no draft, {step:.2f} ms per further MTP draft (its pass {MTP_PASS})')
def tps(n_of, acc, c_of, r): T = sum(1 + sum(x[acc][:n_of(x)]) for x in r); C = sum(c_of(n_of(x)) for x in r); return 1e3 * T / C, T / len(r), np.mean([n_of(x) for x in r])
def cut(x, th, dep):
    n, p = 1, x['cm'][0]
    while n < dep and p >= th: p *= x['cm'][n]; n += 1
    return n
mt = max((tps(lambda x: cut(x, th, dep), 'am', lambda n: cost[n], rows), th, dep) for th in (0.95, 0.9, 0.8, 0.7) for dep in (5, 7)); now = tps(lambda x: cut(x, 0.9, 5), 'am', lambda n: cost[n], rows)
print(f'MTP today (cut 0.9, 5 drafts): {now[0]:.1f} t/s, {now[1]:.2f} tokens/window, {now[2]:.2f} drafts; best cut {mt[1:]}: {mt[0][0]:.1f}')
cd = lambda c: (lambda n: row1 + (step - MTP_PASS) * n + c)
for c in passes:
    fix = max((tps(lambda x: n, 'ad', cd(c), rows), n) for n in range(1, 8)); best = None
    for th in np.arange(0.05, 0.95, 0.05):   # product of the drawn path's top probabilities
        def f(x, th=th):
            n, p = 0, 1.0
            for a, _ in x['cf']:
                p *= a
                if p < th: break
                n += 1
            return n
        v = tps(f, 'ad', cd(c), rows); best = max(best or (v, th), (v, th))
    print(f'DFlash2, pass {c} ms: {fix[1]} drafts always {fix[0][0]:.1f} t/s ({100 * (fix[0][0] / now[0] - 1):+.1f}%); cut {best[1]:.2f} {best[0][0]:.1f} t/s, {best[0][1]:.2f} tokens/window, {best[0][2]:.2f} drafts ({100 * (best[0][0] / now[0] - 1):+.1f}%)')
for w in wl:
    r = [x for x in rows if x['wl'] == w]; a = tps(lambda x: cut(x, 0.9, 5), 'am', lambda n: cost[n], r); b = max(tps(lambda x: n, 'ad', cd(passes[0]), r) for n in range(1, 8)); print(f'  {w:8} MTP {a[0]:.0f}  DFlash2 best fixed length, pass {passes[0]}: {b[0]:.0f} ({100 * (b[0] / a[0] - 1):+.0f}%)')
json.dump(rows, open(dr + f'/rows-{mode}.json', 'w'))
