"""T102: a calibrated stopping rule, cross-validated. usage: policy.py <cost.json> <dump.jsonl>...
Per draft i the drafter's q_i is known before its token is drawn: (1) keep it in the window only if the predicted chance that it is reached and
kept pays for its row; (2) run another drafter pass only if the chance to reach it pays. Neither looks at a token that is then dropped: exact."""
import sys, math, itertools, collections; import numpy as np; import sim
ws = [o for o in sim.W if len(o['x']) >= 7]; c = sim.cost; PASS = np.mean([c[k][3] for k in c]); BASE = {k: c[k][0] - k * PASS for k in c}; b0 = BASE[1] - (BASE[7] - BASE[1]) / 6
print(f'{len(ws)} windows; pass {PASS:.2f} ms, window by drafts', {k: round(v, 2) for k, v in BASE.items()})
lg = lambda p: math.log(max(p, 1e-4) / max(1 - p, 1e-4))
def feats(o):
    F, G, Y = [], [], []
    for i in range(7):
        q = o['q'][i]; m = max(q.values()); ent = -sum(v * math.log(max(v, 1e-12)) for v in q.values()); x = o['x'][i]; ci = min(o['c'][i], .9999)
        F.append([1, lg(ci), lg(min(m, .9999)), ent, i == 0, i / 6, len(q) == 1]); G.append(F[-1] + [math.log(max(q.get(x, 1e-9), 1e-9)), float(q.get(x, 0) >= m - 1e-9)])
        Y.append(min(1.0, o['p'][i].get(x, 0) / max(q.get(x, 1e-9), 1e-9)))
    return np.array(F, float), np.array(G, float), np.array(Y)
D = [feats(o) for o in ws]
def fit(X, y, l2=1.0):
    w = np.zeros(X.shape[1])
    for _ in range(25): p = 1 / (1 + np.exp(-X @ w)); W = p * (1 - p) + 1e-6; w += np.linalg.solve((X * W[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (y - p) - l2 * w)
    return w
sg = lambda z: 1 / (1 + np.exp(-z))
def run(idx, wF, wG, keep, more, depth=7):
    T = C = N = P = 0.0
    for j in idx:
        F, G, Y = D[j]; a = sg(F @ wF); g = sg(G @ wG); r = 1.0; n = 0; np_ = 0; true = 1.0; t = 0.0
        for i in range(depth):
            np_ += 1
            if i and r * a[i] < keep: break
            n += 1; true *= Y[i]; t += true; r *= g[i]
            if r < more: break
        T += 1 + t; C += BASE[n] + np_ * PASS; N += n; P += np_
    return 1e3 * T / C, N / len(idx), P / len(idx), T / len(idx)
def today(idx, th=.9, depth=5):
    T = C = N = 0.0
    for j in idx: n = sim.chain(ws[j]['c'], th, depth); T += 1 + np.cumprod(D[j][2][:n]).sum(); C += BASE[n] + n * PASS; N += n
    return 1e3 * T / C, N / len(idx)
rng = np.random.default_rng(0); order = rng.permutation(len(ws)); folds = np.array_split(order, 5); R = []; B = []
for f in range(5):
    te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f]); XF = np.concatenate([D[j][0] for j in tr]); XG = np.concatenate([D[j][1] for j in tr]); y = np.concatenate([D[j][2] for j in tr]); wF, wG = fit(XF, y), fit(XG, y)
    best = max(((run(tr, wF, wG, k, m)[0], k, m) for k in (.0, .1, .15, .2, .25, .3, .35) for m in (.3, .4, .5, .6, .7, .8, .9)))
    R.append(run(te, wF, wG, best[1], best[2])); B.append(today(te)); print('fold', f, 'keep >=', best[1], 'more >=', best[2], '| today %.1f -> %.1f t/s, drafts %.2f passes %.2f' % (B[-1][0], R[-1][0], R[-1][1], R[-1][2]))
print('mean: today %.1f, calibrated %.1f (%+.1f%%)' % (np.mean([b[0] for b in B]), np.mean([r[0] for r in R]), 100 * (np.mean([r[0] for r in R]) / np.mean([b[0] for b in B]) - 1)))
# What a one-pass block drafter would be worth: all 7 drafts known for a fixed cost, same chance of being kept as the MTP drafter's (x BOOST on the odds)
def block(idx, wF, wG, keep, fixed, boost=1.0):
    T = C = N = 0.0
    for j in idx:
        F, G, Y = D[j]; a = sg(F @ wF); g = sg(G @ wG); r = 1.0; n = 0; true = 1.0; t = 0.0
        for i in range(7):
            if i and r * a[i] < keep: break
            y = Y[i]; y = min(1.0, y * boost / (1 - y + y * boost)) if boost != 1 and 0 < y < 1 else y
            if boost != 1 and Y[i] <= 0: y = 0.0
            n += 1; true *= y; t += true; r *= g[i]
        T += 1 + t; C += BASE[n] + fixed; N += n
    return 1e3 * T / C, N / len(idx), T / len(idx)
al = np.arange(len(ws)); XF = np.concatenate([D[j][0] for j in al]); XG = np.concatenate([D[j][1] for j in al]); y = np.concatenate([D[j][2] for j in al]); wF, wG = fit(XF, y), fit(XG, y); base = today(al)[0]
print('one-pass block drafter, same quality as MTP:'); 
for fixed in (0.6, 1.0, 1.5): b = max((block(al, wF, wG, k, fixed), k) for k in (0, .15, .2, .25, .3, .35)); print(f'  fixed cost {fixed} ms: {b[0][0]:.1f} t/s ({100 * (b[0][0] / base - 1):+.1f}%), {b[0][1]:.2f} drafts, {b[0][2]:.2f} tokens/window, keep >= {b[1]}')
print('cheaper MTP passes, today\'s rule:');
for p in (0.49, 0.40, 0.35, 0.30, 0.25):
    PASS = p; v = max((today(al, th, d)[0], th, d) for th in (.9, .8, .7, .6) for d in (5, 7)); print(f'  pass {p} ms: {today(al)[0]:.1f} t/s ({100 * (today(al)[0] / base - 1):+.1f}%); best rule {v[0]:.1f} (cut {v[1]}, depth {v[2]})')
