#!/usr/bin/env python3
"""Offline comparison of drafting rules on recorded chains (dump.py). usage: sim.py <cost.json> <dump.jsonl> [...]
E[tokens per window] for token-by-token and block verification, by chain rule; cost per window from rowcost.py."""
import json, sys, math
cost = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
W = []; wl = None
for f in sys.argv[2:]:
    for l in open(f):
        o = json.loads(l)
        if 'wl' in o: wl = o['wl']; continue
        o['p'] = [dict(map(tuple, d)) for d in o['p']]; o['q'] = [dict(map(tuple, d)) for d in o['q']]; o['wl'] = wl; W.append(o)
def expect(o, n):
    """expected accepted drafts of the first n: (token verification, block verification)"""
    a = 1.0; tok = 0.0
    for i in range(n):
        x = o['x'][i]; a *= min(1.0, o['p'][i].get(x, 0.0) / max(o['q'][i].get(x, 1e-9), 1e-9)); tok += a
    # block verification (Sun et al. 2024, alg. 2): P(tau >= i) from the independent tests h_i, the longest accepted wins
    pi = 1.0; ps = [1.0]
    for i in range(n):
        x = o['x'][i]; pi = min(1.0, pi * o['p'][i].get(x, 0.0) / max(o['q'][i].get(x, 1e-9), 1e-9)); ps.append(pi)
    none_after = 1.0; blk = 0.0   # going down from n: P(no accept at positions > i)
    for i in range(n, 0, -1):
        if i == n: h = ps[n]
        else:
            r = sum(max(ps[i] * pm - o['q'][i].get(t, 0.0), 0.0) for t, pm in o['p'][i].items()); den = r + 1 - ps[i]; h = r / den if den > 1e-12 else 1.0
        blk += i * h * none_after; none_after *= 1 - h
    return tok, blk
def chain(c, th, depth):
    n = 1; pr = c[0]
    while n < min(depth, len(c)) and pr >= th: pr *= c[n]; n += 1
    return n
def score(rule, ws):
    T = B = C = 0.0; N = 0
    for o in ws:
        n = rule(o); t, b = expect(o, n); T += 1 + t; B += 1 + b; C += cost[n][0]; N += n
    return T, B, C, N
if __name__ == '__main__':
    ws = [o for o in W if len(o['x']) >= 7]; print(len(W), 'windows,', len(ws), 'with a full chain')
    print('rule                     drafts  tokens/window: token  block  gain |  tokens/s: token   block')
    base = None
    for depth in (5, 7):
        for th in (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
            T, B, C, N = score(lambda o: chain(o['c'], th, depth), ws); k = len(ws); r = 1e3 * T / C; rb = 1e3 * B / C
            if depth == 5 and th == 0.9: base = r
            print(f'depth {depth} cut {th:4}          {N / k:5.2f}   {T / k:18.3f} {B / k:6.3f} {100 * (B / T - 1):4.1f}% | {r:15.1f} {rb:7.1f}')
    print('today (depth 5, cut 0.9):', round(base, 1))
