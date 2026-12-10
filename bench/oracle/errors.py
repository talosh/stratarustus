#!/usr/bin/env python3
"""Error vs the exact-math reference (CORRECTNESS: wm-ref is the L3 reference), several dumps side by side.

usage: errors.py <ref-dir> <dir> [<dir> ...] [--all-pos]
Compares on the positions common to ALL dirs (apples to apples) unless --all-pos. Per tapped layer: median and p90
relative L2 of the hidden state vs ref, and worst cosine. Routing (routing.txt dumps only; upstream's routing dump
has no positions): top-k set agreement per token-layer. Logits: KL(ref || dir) mean / p50 / max, top-1, top-5 overlap.
"""
import struct, sys
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))

def read_taps(path):
    b = open(path, 'rb').read()
    magic, ver, n, nt = struct.unpack_from('<4i', b, 0)
    assert magic == 0x50415453 and ver == 1
    layers = struct.unpack_from(f'<{nt}i', b, 16); o = 16 + 4 * nt; rows = {}
    while o < len(b):
        pos, tok = struct.unpack_from('<2i', b, o)
        rows[pos] = (tok, np.frombuffer(b, '<f4', nt * n, o + 8).reshape(nt, n)); o += 8 + nt * n * 4
    return layers, rows

def read_logits(path):
    b = open(path, 'rb').read(); o = 0; rows = {}
    while o < len(b):
        _, t, nv = struct.unpack_from('<3i', b, o); (p0,) = struct.unpack_from('<q', b, o + 16)
        a = np.frombuffer(b, '<f4', t * nv, o + 24).reshape(t, nv)
        for k in range(t): rows[p0 + k] = a[k]
        o += 24 + t * nv * 4
    return rows

def read_routing(path):
    r = {}
    try:
        for line in open(path):
            f = line.split(); r[(int(f[0]), int(f[1]))] = set(int(x.split(':')[0]) for x in f[2:])
    except FileNotFoundError:
        return None
    return r

def logsm(x):
    x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())

def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith('--')]
    ref, oth = dirs[0], dirs[1:]
    rl, rt = read_taps(ref + '/taps.bin'); rlg = read_logits(ref + '/logits.bin'); rr = read_routing(ref + '/routing.txt')
    D = {d: (read_taps(d + '/taps.bin')[1], read_logits(d + '/logits.bin'), read_routing(d + '/routing.txt')) for d in oth}
    tp = set(rt); lp = set(rlg)
    if '--all-pos' not in sys.argv:
        for d in oth: tp &= set(D[d][0]); lp &= set(D[d][1])
    print(f'reference {ref}; tap positions {len(tp)}, logit positions {len(lp)}' + ('' if '--all-pos' in sys.argv else ' (common to all)'))
    names = [d.rstrip('/').split('/')[-1] for d in oth]
    print('layer ' + ''.join(f'| {n[:26]:>26} med/p90 relL2, min cos ' for n in names))
    for li, L in enumerate(rl):
        cells = []
        for d in oth:
            t = D[d][0]; rel, cos = [], []
            for p in sorted(tp & set(t)):
                a = rt[p][1][li].astype(np.float64); b = t[p][1][li].astype(np.float64)
                rel.append(np.linalg.norm(a - b) / np.linalg.norm(a)); cos.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            cells.append(f'| {np.median(rel):9.2e} {np.percentile(rel, 90):9.2e} {min(cos):10.6f}           ')
        print(f'{L:5d} ' + ''.join(cells))
    if rr is not None:
        for d, n in zip(oth, names):
            r = D[d][2]
            if r is None: print(f'routing {n}: no positional routing dump'); continue
            keys = [k for k in rr if k in r and k[0] in tp]
            same = sum(rr[k] == r[k] for k in keys); ov = np.mean([len(rr[k] & r[k]) / len(rr[k]) for k in keys])
            print(f'routing {n}: top-k sets identical {same}/{len(keys)} token-layers ({100*same/len(keys):.2f}%), mean overlap {100*ov:.2f}%')
    for d, n in zip(oth, names):
        lg = D[d][1]; kls = []; t1 = t5 = 0
        ps = sorted(lp & set(lg))
        for p in ps:
            la, lb = logsm(rlg[p]), logsm(lg[p]); kls.append(float((np.exp(la) * (la - lb)).sum()))
            ta, tb = np.argsort(-rlg[p])[:5], np.argsort(-lg[p])[:5]; t1 += ta[0] == tb[0]; t5 += len(set(ta) & set(tb)) / 5
        k = np.array(kls)
        print(f'logits {n}: n={len(ps)} KL mean {k.mean():.3e} p50 {np.median(k):.3e} max {k.max():.3e}; top-1 {100*t1/len(ps):.2f}%  top-5 {100*t5/len(ps):.2f}%')

main()
