#!/usr/bin/env python3
"""L3 logit agreement between oracle-format dumps (bench/oracle/dump.sh, strata-wm ref-forward).

usage: kl.py <ref-dir> <dir> [<dir> ...] [--from P] [--per-pos]
For each dir: positions common with the reference (the last record per position wins, as oracle-compare),
non-finite rows rejected, FP64 log-softmax, mean / p50 / max KL(ref || dir), top-1 agreement, top-5 overlap
(|intersection| / 5). Logits at position p are the prediction after input token p.
"""
import struct, sys
import numpy as np

def read_logits(path):
    b = open(path, 'rb').read(); o = 0; rows = {}
    while o < len(b):
        magic, t, nv = struct.unpack_from('<3i', b, o)
        assert magic == 0x53474F4C, f'{path}: bad magic at {o}'
        (pos0,) = struct.unpack_from('<q', b, o + 16)
        a = np.frombuffer(b, dtype='<f4', count=t * nv, offset=o + 24).reshape(t, nv)
        for k in range(t):
            rows[pos0 + k] = a[k]
        o += 24 + t * nv * 4
    return rows

def logsm(x):
    x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())

def compare(ref, oth, lo, per_pos):
    ps = sorted(p for p in ref if p in oth and p >= lo)
    kls, t1, t5, bad = [], 0, 0, 0
    for p in ps:
        a, b = ref[p], oth[p]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            bad += 1; continue
        la, lb = logsm(a), logsm(b)
        kl = float((np.exp(la) * (la - lb)).sum()); kls.append(kl)
        ta, tb = np.argsort(-a)[:5], np.argsort(-b)[:5]
        t1 += ta[0] == tb[0]; t5 += len(set(ta) & set(tb)) / 5
        if per_pos: print(f'    pos {p}: KL {kl:.3e} top1 {ta[0]}/{tb[0]}')
    n = len(kls); k = np.array(kls)
    return dict(n=n, nonfinite=bad, kl_mean=k.mean(), kl_p50=np.median(k), kl_max=k.max(), top1=t1 / n, top5=t5 / n)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    lo = int(sys.argv[sys.argv.index('--from') + 1]) if '--from' in sys.argv else 0
    if '--from' in sys.argv: args.remove(str(lo))
    ref = read_logits(args[0] + '/logits.bin')
    print(f'reference {args[0]}: {len(ref)} positions')
    for d in args[1:]:
        r = compare(ref, read_logits(d + '/logits.bin'), lo, '--per-pos' in sys.argv)
        print(f"{d}: n={r['n']} KL mean {r['kl_mean']:.3e} p50 {r['kl_p50']:.3e} max {r['kl_max']:.3e}; "
              f"top-1 {100*r['top1']:.2f}%  top-5 overlap {100*r['top5']:.2f}%" + (f"  ({r['nonfinite']} non-finite)" if r['nonfinite'] else ''))

if __name__ == "__main__":
    main()
