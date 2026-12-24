#!/usr/bin/env python3
"""T109: how many tokens per window DFlash2 would keep on recorded replies, against the MTP drafter on the same replies.
usage: evaluate.py <model.safetensors> <collect dir> [vocab: mtp|full] [stride]  (writes <dir>/dflash.npz)
Along a recorded reply y the chance that a draft drawn from q is accepted, given that the model emits y, is min(1, q(y) / p(y))."""
import json, os, struct, sys, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ref import *
MDL = '/nvme/stratarustus-data/models/qwen4-35b-a3b'; path, dr = sys.argv[1], sys.argv[2]; mode = sys.argv[3] if len(sys.argv) > 3 else 'mtp'; stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1
T, m, _ = gguf(MDL + '/trunk40-UD-Q6_K_XL.gguf'); vocab = np.fromfile(MDL + '/mtp-rt/draft_vocab.bin', np.uint32).astype(np.int64) if mode == 'mtp' else np.arange(248320); vocab = np.sort(vocab)
net = DFlash2(path, rows_f32(T, m, 'token_embd.weight', [MASK])[0], vocab, rows_f32(T, m, 'output.weight', vocab)); print('vocabulary', len(vocab), flush=True)
R = json.load(open(dr + '/replies.json'))
# p along each reply, from the recorded windows
W = {}; cur = None
for l in open(dr + '/windows.jsonl'):
    o = json.loads(l)
    if 'wl' in o: cur = (o['wl'], o['seed']); W[cur] = []; continue
    W[cur].append(o)
# the vectors, by request in file order: a request starts at position 0 of layer 20, or wherever its first rows lie
taps = []; f = open(dr + '/taps.bin', 'rb'); last = -1
while True:
    h = f.read(12)
    if len(h) < 12: break
    li, p0, n = struct.unpack('<iii', h); a = np.frombuffer(f.read(n * D * 4), np.float32).reshape(n, D)
    if li == TAPS[0]:
        if p0 <= last or not taps: taps.append({})
        last = p0
    taps[-1].setdefault(li, []).append((p0, a))
taps = [t for t in taps if sum(a.shape[0] for _, a in t[TAPS[0]]) > 60 or len(taps) == len(R)]
assert len(taps) == len(R), (len(taps), len(R))
def starts(r):
    """reply indices of the anchors: the last token before each recorded window"""
    y, s, a = r['reply'], 1, []
    for o in W[(r['wl'], r['seed'])]:
        if s >= len(y): break
        k = 0
        while k < len(o['x']) and s + k < len(y) and o['x'][k] == y[s + k]: k += 1
        a.append(s - 1); s += k + 1
    return a
out = []; t0 = time.time()
for r, tp in zip(R, taps):
    seq = r['prompt'] + r['reply']; n0 = len(r['prompt']); X = {}
    for li in TAPS:
        v = sorted(tp[li], key=lambda x: x[0]); pos0 = v[0][0]; X[li] = np.concatenate([a for _, a in v])
        assert all(v[i][0] + v[i][1].shape[0] == v[i + 1][0] for i in range(len(v) - 1))
    feat = cp.asarray(np.concatenate([X[li] for li in TAPS], 1)); assert pos0 == 0 or pos0 <= n0 - WIN, (pos0, n0); assert pos0 + feat.shape[0] >= len(seq), (pos0 + feat.shape[0], len(seq))
    ctx = net.context(feat, cp.arange(feat.shape[0]) + pos0); emb = None
    # anchors: the reply tokens a recorded window started from (position P = n0 + i), the next 7 tokens known
    anc = [n0 + i for i in starts(r)[::stride] if n0 + i < len(seq) - 7]; E = cp.asarray(rows_f32(T, m, 'token_embd.weight', [seq[p] for p in anc]))
    res = []
    for i in range(0, len(anc), 32):
        P = anc[i:i + 32]; hid = net.hidden(E[i:i + 32], P, ctx, pos0); ids, sc, U = net.lattice(hid, [seq[p] for p in P]); ids, sc, U = cp.asnumpy(ids), cp.asnumpy(sc), cp.asnumpy(U)
        for j, p in enumerate(P): res.append((p - n0, vocab[ids[j]], sc[j], U[j]))
    out.append((r['wl'], r['seed'], res)); print(r['wl'], r['seed'], len(anc), 'anchors', f'{time.time() - t0:.0f} s', flush=True)
np.savez(dr + f'/dflash-{mode}.npz', wl=[o[0] for o in out], seed=[o[1] for o in out], n=[len(o[2]) for o in out], at=np.concatenate([[x[0] for x in o[2]] for o in out]), ids=np.concatenate([np.stack([x[1] for x in o[2]]) for o in out]).astype(np.int32),
         sc=np.concatenate([np.stack([x[2] for x in o[2]]) for o in out]).astype(np.float32), U=np.concatenate([np.stack([x[3] for x in o[2]]) for o in out]).astype(np.float32))
