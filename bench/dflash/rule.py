#!/usr/bin/env python3
"""When to stop drafting (MTP): calibrated rules, cross-validated by reply, on windows recorded with 7 drafts each (collect.py).
usage: rule.py <rowcost.json> <collect dir> [...]   env FEATS=simple|base|hist|logp|ent, OUT=<coefficients.json>
Per draft i the drafter's distribution is known before its token is drawn: the draft joins the window only if the predicted chance that it is reached and
kept is >= KEEP, another pass runs only if the chance to reach it is >= MORE. Neither looks at a token that is then dropped, so the output stays exact."""
import collections, json, math, os, sys
import numpy as np
fs, dirs = sys.argv[1].split(','), sys.argv[2:]; FEATS = os.environ.get('FEATS', 'simple'); HIST = FEATS == 'hist'
COLS = dict(base=[0, 1, 2, 3, 4, 5, 6], hist=[0, 1, 2, 3, 4, 5, 6, 7, 8], simple=[0, 1, 3, 4, 5], logp=[0, 1, 4, 5], ent=[0, 3, 4, 5])[FEATS]   # simple: 1, logit of the drafter's top probability, entropy of the drawn distribution, first draft, draft / 6
def cost(f): c = {int(k): v for k, v in json.load(open(f)).items()}; ps = float(np.mean([c[k][3] for k in c])); b = {k: c[k][0] - k * ps for k in c}; b[0] = b[1] - (b[7] - b[1]) / 6; return np.array([b[k] for k in range(8)]), ps
BV, PASS = cost(fs[0]); lg = lambda p: math.log(max(p, 1e-4) / max(1 - p, 1e-4)); rows = []
for dr in dirs:
    R = {(r['wl'], r['seed']): r['reply'] for r in json.load(open(dr + '/replies.json'))}; key = None
    for l in open(dr + '/windows.jsonl'):
        o = json.loads(l)
        if 'wl' in o: key = (dr, o['wl'], o['seed']); y = R[(o['wl'], o['seed'])]; s = 1; e1 = e2 = 0.0; seen = 0; continue
        if s >= len(y): continue
        k = 0
        while k < len(o['x']) and s + k < len(y) and o['x'][k] == y[s + k]: k += 1
        if len(o['x']) == 7:
            F, G, Y = [], [], []
            for i in range(7):
                q = dict(map(tuple, o['q'][i])); p = dict(map(tuple, o['p'][i])); x = o['x'][i]; v = np.array(list(q.values())); f = [1, lg(min(o['c'][i], .9999)), lg(min(v.max(), .9999)), float(-(v * np.log(np.maximum(v, 1e-12))).sum()), float(i == 0), i / 6, float(len(q) == 1)] + [e1, e2]
                F.append(f); G.append(f + [math.log(max(q.get(x, 1e-9), 1e-9)), float(q.get(x, 0) >= v.max() - 1e-9)]); Y.append(min(1.0, p.get(x, 0) / max(q.get(x, 1e-9), 1e-9)))
            rows.append((key, o['c'], F, G, Y))
            # history: how the drafts actually verified by a rule of about 3 drafts went, against the drafter's own confidence
            for i in range(min(k + 1, 3)):
                q = dict(map(tuple, o['q'][i])); r = float(i < k) - min(1.0, max(q.values())); e1 = 0.8 * e1 + 0.2 * r; e2 = 0.95 * e2 + 0.05 * r
        s += k + 1
K = [r[0] for r in rows]; C, F, G, Y = (np.array([r[j] for r in rows], float) for j in (1, 2, 3, 4)); nf = F.shape[2]; F = F[:, :, COLS]; G = G[:, :, COLS + ([nf, nf + 1] if FEATS != 'simple' else [nf])]; CY = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(np.cumprod(Y, 1), 1)], 1); sg = lambda z: 1 / (1 + np.exp(-z)); acc = np.cumprod(Y, 1)
def fit(X, y, l2=1.0):
    w = np.zeros(X.shape[1])
    for _ in range(25): p = sg(X @ w); H = p * (1 - p) + 1e-6; w += np.linalg.solve((X * H[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (y - p) - l2 * w)
    return w
def res(ix, n, ps): T, D = (1 + CY[ix, n]).sum(), (BV[n] + ps * PASS).sum(); return 1e3 * T / D, T / len(ix), n.mean(), ps.mean()
def today(ix, th=.9, dep=5): n = 1 + (np.cumprod(C[ix], 1)[:, :dep - 1] >= th).cumprod(1).sum(1); return res(ix, n, n)
def rule(ix, wF, wG, keep, more):
    a, g = sg(F[ix] @ wF), sg(G[ix] @ wG); r = np.concatenate([np.ones((len(ix), 1)), np.cumprod(g, 1)], 1); n = np.zeros(len(ix), int); ps = np.zeros(len(ix), int); on = np.ones(len(ix), bool)
    for j in range(7): ps += on; on = on & ((j == 0) | (r[:, j] * a[:, j] >= keep)); n += on; on = on & (r[:, j + 1] >= more)
    return res(ix, n, ps)
def oracle(ix): n = np.minimum((np.random.default_rng(3).random((len(ix), 7)) < Y[ix]).cumprod(1).sum(1), 7); m = np.maximum(n, 1); T, D = (1 + n).sum(), (BV[m] + m * PASS).sum(); return 1e3 * T / D, T / len(ix), m.mean(), m.mean()
keys = sorted(set(K)); perm = np.random.default_rng(0).permutation(len(keys)); fo = np.array([{k: perm[i] % 6 for i, k in enumerate(keys)}[k] for k in K]); out = collections.defaultdict(list); wt = []; KS, MS = (0, .1, .15, .2, .25, .3), (.3, .35, .4, .45, .5, .55, .6)
fitall = lambda ix: (fit(F[ix].reshape(-1, F.shape[2]), Y[ix].reshape(-1)), fit(G[ix].reshape(-1, G.shape[2]), Y[ix].reshape(-1)))
for f in range(6):
    te, tr = np.nonzero(fo == f)[0], np.nonzero(fo != f)[0]; wt.append(len(te)); w = fitall(tr); b = max((rule(tr, *w, k, m)[0], k, m) for k in KS for m in MS); out['today (0.9, 5 drafts)'].append(today(te)); out['best single cut'].append(today(te, *max((today(tr, th, d)[0], th, d) for th in (.95, .9, .85, .8, .7) for d in (5, 6, 7))[1:])); out['calibrated'].append(rule(te, *w, *b[1:])); out['oracle (knows what is kept)'].append(oracle(te))
print(len(K), 'windows,', len(keys), 'replies; pass', round(PASS, 3), 'ms; window', BV.round(2)); b0 = np.average([r[0] for r in out['today (0.9, 5 drafts)']], weights=wt)
for k, v in out.items(): m = np.average(np.array(v), axis=0, weights=wt); print(f'{k:28} {m[0]:6.1f} t/s ({100 * (m[0] / b0 - 1):+5.1f}%) {m[1]:.2f} tokens, {m[2]:.2f} drafts, {m[3]:.2f} passes per window')
al = np.arange(len(K)); wF, wG = fitall(al); b = max((rule(al, wF, wG, k, m)[0], k, m) for k in KS for m in MS); print('all data: keep >=', b[1], 'more >=', b[2]); print(' F', wF.round(4).tolist()); print(' G', wG.round(4).tolist())
for d in dirs: ix = np.array([i for i, k in enumerate(K) if k[0] == d]); t, r = today(ix), rule(ix, wF, wG, *b[1:]); print(f'  {os.path.basename(d):5} {t[0]:.1f} -> {r[0]:.1f} ({100 * (r[0] / t[0] - 1):+.1f}%)  ' + ' '.join(f"{w} {100 * (rule(j, wF, wG, *b[1:])[0] / today(j)[0] - 1):+.1f}%" for w in sorted({k[1] for k in K if k[0] == d}) for j in [np.array([i for i, k in enumerate(K) if k[0] == d and k[1] == w])]))
if os.environ.get('OUT'): json.dump(dict(F=wF.tolist(), G=wG.tolist(), keep=b[1], more=b[2], hist=HIST), open(os.environ['OUT'], 'w'))
