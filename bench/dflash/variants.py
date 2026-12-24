"""T109: is the reference read correctly? Mean chance that the first drafts are kept, for other conventions. usage: variants.py <model> <collect dir>"""
import json, struct, sys, os, time
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], 'mtp', '1']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluate.py')).read(); exec(src[:src.index('out = []; t0 = time.time()')]); exec(src[src.index('def starts(r):'):src.index('for r, tp in zip(R, taps):')])
import ref
def P_of(r):
    y = r['reply']; P = {}; s = 1
    for o in W[(r['wl'], r['seed'])]:
        if s >= len(y): break
        k = 0
        while k < len(o['x']) and s + k < len(y) and o['x'][k] == y[s + k]: k += 1
        for j in range(min(k + 1, len(o['p']))): P.setdefault(s + j, dict(map(tuple, o['p'][j])))
        s += k + 1
    return P
def run(shift=0, order=(0, 1, 2, 3, 4), rope_=None, noconv=False, nosel=False, drop=0, sub=6):
    acc = np.zeros(7); n = 0; keep = ref.rope; 
    if rope_: ref.rope = rope_
    for r, tp in list(zip(R, taps))[:12]:
        seq = r['prompt'] + r['reply']; n0 = len(r['prompt']); X = {li: np.concatenate([a for _, a in sorted(tp[li], key=lambda x: x[0])]) for li in TAPS}; feat = cp.asarray(np.concatenate([X[TAPS[o]] for o in order], 1)); pos = cp.arange(feat.shape[0]) - shift
        ctx = net.context(feat, pos); P = P_of(r); anc = [n0 + i for i in starts(r)[::sub] if n0 + i < len(seq) - 7 and all(i + 1 + j in P for j in range(7))]
        if not anc: continue
        E = cp.asarray(rows_f32(T, m, 'token_embd.weight', [seq[p] for p in anc])); hid = net.hidden(E, anc, [(k[:len(k) - drop], v[:len(v) - drop]) for k, v in ctx] if drop else ctx, 0); ids, sc, U = [cp.asnumpy(x) for x in net.lattice(hid, [seq[p] for p in anc])]
        for i, p in enumerate(anc):
            a, prev = 1.0, 0
            for j in range(7):
                t = r['reply'][p - n0 + 1 + j]; row = U[i][j] if nosel else sc[i][j][prev]; q = np.exp(row - row.max()); q /= q.sum(); h = np.nonzero(vocab[ids[i][j]] == t)[0]
                if not len(h): break
                a *= min(1.0, float(q[h[0]]) / max(P[p - n0 + 1 + j].get(t, 1e-9), 1e-9)); acc[j] += a; prev = int(h[0])
            n += 1
    ref.rope = keep; return acc / n, n
def inter(x, pos):
    f = 1.0 / (1e7 ** (cp.arange(0, HD, 2, dtype=cp.float64) / HD)); a = pos.astype(cp.float64)[:, None] * f[None]; c, s = cp.cos(a).astype(cp.float32)[:, None], cp.sin(a).astype(cp.float32)[:, None]; y = cp.empty_like(x); u, v = x[..., 0::2], x[..., 1::2]; y[..., 0::2] = u * c - v * s; y[..., 1::2] = v * c + u * s; return y
for name, kw in [('as read', {}), ('context one position later', dict(shift=-1)), ('context one position earlier', dict(shift=1)), ('rotary pairs interleaved', dict(rope_=inter)), ('taps in reverse order', dict(order=(4, 3, 2, 1, 0))), ('no selector (unary scores)', dict(nosel=True))]:
    a, n = run(**kw); print(f'{name:32} {1 + a.sum():.3f} tokens per window  ', ' '.join(f'{x:.2f}' for x in a), f' ({n})', flush=True)
