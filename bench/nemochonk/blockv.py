"""NM128: block verification (Sun et al., arXiv 2403.10444) against token verification.
blockv.py test: by enumeration, whether the output's distribution stays the model's, also when drafting stops by what has been drawn
blockv.py DUMP..: expected tokens kept a window on windows recorded with WM_SPEC_DUMP"""
import sys, json, itertools, numpy as np
def h_block(ps, qs, xs):
    """chance that prefix i+1 is taken when it is looked at; p[i], q[i]: distributions behind i drafts; also the shares p_i"""
    n = len(xs); a = 1.0; h = []; s = [1.0]
    for i, x in enumerate(xs):
        a = min(1.0, a * ps[i].get(x, 0.0) / qs[i][x]); s.append(a)
        if i + 1 < n:
            r = sum(max(a * v - qs[i + 1].get(t, 0.0), 0.0) for t, v in ps[i + 1].items()); d = r + 1 - a; h.append(r / d if d > 1e-15 else 1.0)
        else: h.append(a)
    return h, s
def length(h):
    """P(tau = k)"""
    n = len(h); o = [0.0] * (n + 1); rest = 1.0
    for k in range(n, 0, -1): o[k] = rest * h[k - 1]; rest *= 1 - h[k - 1]
    o[0] = rest; return o
def test():
    rng = np.random.default_rng(1); V, N = 3, 3; worst = 0.0; gain = []
    for case in range(200):
        P = {}; Q = {}; go = {}
        for n in range(N + 1):
            for c in itertools.product(range(V), repeat=n):
                k = [0.3, 1.0][case % 2]; P[c] = dict(enumerate(rng.dirichlet([k] * V))); Q[c] = dict(enumerate(rng.dirichlet([k] * V))); go[c] = n == 0 or (n < N and rng.random() < 0.7)
        # the first N + 1 tokens: what a window gives, then the model
        out = {}; et = eb = 0.0
        def model(c, w):
            if len(c) == N + 1: out[c] = out.get(c, 0.0) + w; return
            for t, v in P[c].items(): model(c + (t,), w * v)
        def walk(c, w):
            nonlocal et, eb
            if go[c]:
                for t, v in Q[c].items(): walk(c + (t,), w * v)
                return
            n = len(c); ps = [P[c[:i]] for i in range(n + 1)]; qs = [Q[c[:i]] for i in range(n)]; h, s = h_block(ps, qs, c)
            a = 1.0
            for i in range(n): a *= min(1.0, ps[i][c[i]] / qs[i][c[i]]); et += w * a
            for k, v in enumerate(length(h)):
                eb += w * v * k
                if v <= 0: continue
                r = ps[k] if k == n else {t: max(s[k] * x - qs[k][t], 0.0) for t, x in ps[k].items()}; z = sum(r.values())
                for t, x in r.items(): model(c[:k] + (t,), w * v * x / z)
        walk((), 1.0)
        for c in itertools.product(range(V), repeat=N + 1):
            t = 1.0
            for i in range(N + 1): t *= P[c[:i]][c[i]]
            worst = max(worst, abs(out.get(c, 0.0) - t))
        gain.append(eb / et)
    print("largest difference of a probability %.1e; kept %.3f times as many on average (least %.4f)" % (worst, np.mean(gain), min(gain)))
if sys.argv[1] == "test": test(); sys.exit()
for f in sys.argv[1:]:
    T = []; B = []; L = []
    for l in open(f):
        w = json.loads(l); x = w["x"]; ps = [dict(map(tuple, r)) for r in w["p"]]; qs = [dict(map(tuple, r)) for r in w["q"]]; n = len(x)
        if not n or any(x[i] not in qs[i] for i in range(n)): continue
        h, _ = h_block(ps, qs, x); a = 1.0; t = 0.0
        for i in range(n): a *= min(1.0, ps[i].get(x[i], 0.0) / qs[i][x[i]]); t += a
        T.append(t); B.append(sum(k * v for k, v in enumerate(length(h)))); L.append(n)
    T, B, L = map(np.array, (T, B, L)); d = B - T; m = len(T)
    print("%s: %d windows, %.2f drafts each; kept by token %.4f, by block %.4f (+%.2f %% +- %.2f); tokens a window %.3f -> %.3f (+%.2f %%)" % (f.split("/")[-1], m, L.mean(), T.mean(), B.mean(), 100 * d.mean() / T.mean(), 100 * d.std() / m**.5 / T.mean(), 1 + T.mean(), 1 + B.mean(), 100 * d.mean() / (1 + T.mean())))
    for n in range(1, int(L.max()) + 1): k = L == n; k.sum() and print("   %d drafts: %5d windows, %.3f -> %.3f" % (n, k.sum(), T[k].mean(), B[k].mean()))
