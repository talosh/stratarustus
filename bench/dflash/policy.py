#!/usr/bin/env python3
"""T109: MTP and DFlash2 with their best rules on the same windows, cross-validated by reply. usage: policy.py <mtp|full> <rowcost.json>[,<rowcost for DFlash2>] <collect dir> [...]
DFlash2's drawn path is simulated exactly: up to the first rejection it is the reply (a draft is accepted, given the emitted token y, with chance
min(1, q(y) / p(y))), a rejected draft is drawn from max(q - p, 0), later ones from q."""
import collections, json, math, sys
import numpy as np
mode, cf, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
def cost(f):   # window by drafts without its drafter passes, ms per pass
    c = {int(k): v for k, v in json.load(open(f)).items()}; ps = float(np.mean([c[k][3] for k in c])); b = {k: c[k][0] - k * ps for k in c}; b[0] = b[1] - (b[7] - b[1]) / 6; return b, ps
fs = cf.split(','); (BASE, PASS), (BASED, _) = cost(fs[0]), cost(fs[-1])   # second file: the window's cost for DFlash2 (host rows not gathered early)
import os
TQ, PQ = float(os.environ.get('TQ', 0.7)), float(os.environ.get('PQ', 0.9))   # DFlash2's distribution: temperature, then top-p (qsweep.py)
def sharp(x):
    e = np.exp((x - x.max()) / TQ); q = e / e.sum()
    if PQ < 1: o = np.argsort(-q); c = np.cumsum(q[o]) - q[o]; q[o[c >= PQ]] = 0; q /= q.sum()
    return q
lg = lambda p: math.log(max(p, 1e-4) / max(1 - p, 1e-4)); rng = np.random.default_rng(1); DRAWS = 3
def qf(q, i):   # features of a distribution before its token is drawn
    q = np.asarray(q); m = q.max(); return [1, lg(min(m, .9999)), float(-(q * np.log(np.maximum(q, 1e-12))).sum()), i == 0, i / 6, float((q > 1e-6).sum() == 1)]
W = []
for dr in dirs:
    R = {(r['wl'], r['seed']): r['reply'] for r in json.load(open(dr + '/replies.json'))}; Z = dict(np.load(dr + f'/dflash-{mode}.npz')); off = np.cumsum([0, *Z['n']]); DF = {(str(w), int(s)): {int(Z['at'][j]): j for j in range(off[i], off[i + 1])} for i, (w, s) in enumerate(zip(Z['wl'], Z['seed']))}
    ws = collections.OrderedDict(); cur = None
    for l in open(dr + '/windows.jsonl'):
        o = json.loads(l)
        if 'wl' in o: cur = (o['wl'], o['seed']); ws[cur] = []
        else: ws[cur].append(o)
    for key, v in ws.items():
        y = R[key]; P = {}; st = []; s = 1
        for o in v:
            if s >= len(y): break
            k = 0
            while k < len(o['x']) and s + k < len(y) and o['x'][k] == y[s + k]: k += 1
            for j in range(min(k + 1, len(o['p']))): P.setdefault(s + j, dict(map(tuple, o['p'][j])))
            st.append((s, o)); s += k + 1
        for s, o in st:
            if len(o['x']) < 7 or s + 7 >= len(y) or s - 1 not in DF[key] or any(s + j not in P for j in range(7)): continue
            F, G, Y = [], [], []
            for i in range(7):
                q = dict(map(tuple, o['q'][i])); p = dict(map(tuple, o['p'][i])); x = o['x'][i]; f = qf(list(q.values()), i) + [lg(min(o['c'][i], .9999))]; F.append(f); G.append(f + [math.log(max(q.get(x, 1e-9), 1e-9)), float(q.get(x, 0) >= max(q.values()) - 1e-9)]); Y.append(min(1.0, p.get(x, 0) / max(q.get(x, 1e-9), 1e-9)))
            J = DF[key][s - 1]; ids, sc = Z['ids'][J], Z['sc'][J]; sims = []
            for _ in range(DRAWS):
                f2, prev, alive, acc = [], 0, True, 0
                for j in range(7):
                    q = sharp(sc[j][prev]); f = qf(q, j)
                    if alive:
                        t = y[s + j]; p = P[s + j]; h = np.nonzero(ids[j] == t)[0]; r = min(1.0, float(q[h[0]]) / max(p.get(t, 1e-9), 1e-9)) if len(h) else 0.0
                        if rng.random() < r: x = int(h[0]); acc += 1
                        else: alive = False; rest = np.maximum(q - np.array([p.get(int(t2), 0.0) for t2 in ids[j]]), 0); x = int(rng.choice(16, p=rest / rest.sum())) if rest.sum() > 0 else int(q.argmax())
                    else: x = int(rng.choice(16, p=q))
                    f2.append(f + [math.log(max(float(q[x]), 1e-9)), float(q[x] >= q.max() - 1e-9)]); prev = x
                sims.append((np.array(f2, float), acc))
            W.append(dict(key=(dr, *key), c=o['c'], F=np.array(F, float), G=np.array(G, float), Y=np.array(Y), S=sims))
def fit(X, y, l2=1.0):
    w = np.zeros(X.shape[1])
    for _ in range(25): p = 1 / (1 + np.exp(-X @ w)); H = p * (1 - p) + 1e-6; w += np.linalg.solve((X * H[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (y - p) - l2 * w)
    return w
sg = lambda z: 1 / (1 + np.exp(-z))
Cc, FF, GG, YY = (np.array([w[k][:7] if k == 'c' else w[k] for w in W], float) for k in ('c', 'F', 'G', 'Y')); SF = np.array([[f for f, _ in w['S']] for w in W]); AC = np.array([[a for _, a in w['S']] for w in W]); CY = np.concatenate([np.zeros((len(W), 1)), np.cumsum(np.cumprod(YY, 1), 1)], 1)
Bv, Bd = np.array([BASE[k] for k in range(8)]), np.array([BASED[k] for k in range(8)])
def today(ix, th=.9, dep=5):
    pr = np.cumprod(Cc[ix], 1); n = 1 + (pr[:, :dep - 1] >= th).cumprod(1).sum(1); T, C = (1 + CY[ix, n]).sum(), (Bv[n] + n * PASS).sum(); return 1e3 * T / C, T / len(ix), n.mean()
def mtp(ix, wF, wG, keep, more):
    a, g = sg(FF[ix] @ wF), sg(GG[ix] @ wG); r = np.concatenate([np.ones((len(ix), 1)), np.cumprod(g, 1)], 1)   # r[j]: chance that drafts 0 .. j - 1 are all kept
    n = np.zeros(len(ix), int); ps = np.zeros(len(ix), int); on = np.ones(len(ix), bool)
    for j in range(7): ps += on; on = on & ((j == 0) | (r[:, j] * a[:, j] >= keep)); n += on; on = on & (r[:, j + 1] >= more)
    T, C = (1 + CY[ix, n]).sum(), (Bv[n] + ps * PASS).sum(); return 1e3 * T / C, T / len(ix), n.mean()
def dfl(ix, wS, keep, fixed):
    n = (np.cumprod(sg(SF[ix] @ wS), 2) >= keep).cumprod(2).sum(2); T, C = (1 + np.minimum(n, AC[ix])).sum(), (Bd[n] + fixed).sum(); return 1e3 * T / C, T / n.size, n.mean()
keys = sorted({w['key'] for w in W}); fold = {k: i % 6 for i, k in enumerate(np.random.default_rng(0).permutation(len(keys)))}; fo = np.array([fold[keys.index(w['key'])] for w in W]); res = collections.defaultdict(list); wt = []
for f in range(6):
    te = np.nonzero(fo == f)[0]; tr = np.nonzero(fo != f)[0]; wt.append(len(te)); Y = np.concatenate([W[i]['Y'] for i in tr]); wF, wG = fit(np.concatenate([W[i]['F'] for i in tr]), Y), fit(np.concatenate([W[i]['G'] for i in tr]), Y)
    A, B = [], []
    for i in tr:
        for s, acc in W[i]['S']:
            for j in range(min(acc + 1, 7)): A.append(s[j]); B.append(float(j < acc))
    wS = fit(np.array(A), np.array(B)); res['MTP today'].append(today(te)); b = max((mtp(tr, wF, wG, k, m)[0], k, m) for k in (0, .1, .2, .3) for m in (.3, .4, .5, .6, .7)); res['MTP calibrated'].append(mtp(te, wF, wG, *b[1:]))
    for fx in (0.4, 0.5, 0.6, 0.7, 0.8): k = max((dfl(tr, wS, k, fx)[0], k) for k in (.15, .2, .25, .3, .35, .4))[1]; res[f'DFlash2, pass {fx} ms'].append(dfl(te, wS, k, fx))
print(len(W), 'windows from', len(keys), 'replies; MTP pass', round(PASS, 2), 'ms, window', {k: round(v, 1) for k, v in sorted(BASE.items())}, 'for DFlash2', {k: round(v, 1) for k, v in sorted(BASED.items())}); b0 = np.average([r[0] for r in res['MTP today']], weights=wt)
for k, v in res.items(): m = np.average(np.array(v), axis=0, weights=wt); print(f'{k:24} {m[0]:6.1f} t/s ({100 * (m[0] / b0 - 1):+5.1f}%)  {m[1]:.2f} tokens and {m[2]:.2f} drafts per window')
print('all 7 verified: MTP %.2f, DFlash2 %.2f tokens per window; first draft kept %.2f, %.2f' % (1 + np.mean([np.cumprod(w['Y']).sum() for w in W]), 1 + np.mean([a for w in W for _, a in w['S']]), np.mean([w['Y'][0] for w in W]), np.mean([a >= 1 for w in W for _, a in w['S']])))
