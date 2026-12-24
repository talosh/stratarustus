"""T109: DFlash2's own distribution, sharpened (temperature) or cut (top-p) before drafting: any q keeps the output exact, the best one is accepted most.
usage: qsweep.py <mtp|full> <collect dir> [...]"""
import collections, json, sys
import numpy as np
mode, dirs = sys.argv[1], sys.argv[2:]
def q_of(row, T, tp):
    e = np.exp((row - row.max(-1, keepdims=True)) / T); q = e / e.sum(-1, keepdims=True)
    if tp < 1:
        o = np.argsort(-q, -1); s = np.take_along_axis(q, o, -1); c = np.cumsum(s, -1) - s; s = np.where(c < tp, s, 0); q = np.zeros_like(q); np.put_along_axis(q, o, s, -1); q /= q.sum(-1, keepdims=True)
    return q
P_, IDS, SC, YS = [], [], [], []
for dr in dirs:
    R = {(r['wl'], r['seed']): r['reply'] for r in json.load(open(dr + '/replies.json'))}; Z = dict(np.load(dr + f'/dflash-{mode}.npz')); off = np.cumsum([0, *Z['n']]); DF = {(str(w), int(s)): {int(Z['at'][j]): j for j in range(off[i], off[i + 1])} for i, (w, s) in enumerate(zip(Z['wl'], Z['seed']))}
    ws = collections.OrderedDict()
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
            st.append(s); s += k + 1
        for s in st:
            if s + 7 >= len(y) or s - 1 not in DF[key] or any(s + j not in P for j in range(7)): continue
            J = DF[key][s - 1]; IDS.append(Z['ids'][J]); SC.append(Z['sc'][J]); YS.append(y[s:s + 7]); P_.append([P[s + j].get(y[s + j], 1e-9) for j in range(7)])
IDS, SC, YS, PY = np.array(IDS), np.array(SC, float), np.array(YS), np.array(P_); N = len(YS); hit = IDS == YS[:, :, None]; has = hit.any(2); slot = hit.argmax(2)
prev = np.concatenate([np.zeros((N, 1), int), slot[:, :-1]], 1); row = SC[np.arange(N)[:, None], np.arange(7)[None], prev]   # [N, 7, 16] scores given the reply's previous token
print(N, 'windows, reply token among the 16 candidates', np.round(has.mean(0), 2)); base = None
for T in (1.0, 0.9, 0.8, 0.7, 0.6):
    for tp in (1.0, 0.95, 0.9, 0.8):
        q = q_of(row, T, tp); qy = np.take_along_axis(q, slot[:, :, None], 2)[:, :, 0] * has; a = np.cumprod(np.minimum(1, qy / PY), 1); v = 1 + a.sum(1).mean(); base = base or v; print(f'T {T} top-p {tp}: {v:.3f} tokens per window ({100 * (v / base - 1):+.1f}%)  ' + ' '.join(f'{x:.2f}' for x in a.mean(0)))
