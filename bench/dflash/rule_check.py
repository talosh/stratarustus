#!/usr/bin/env python3
"""T110: does the engine stop drafting where the fitted rule says? Runs sampled replies with the rule on, recomputes every decision from the recorded
distributions with the coefficients in serve.rs, and compares drafts and tokens per window with rule.py's prediction. usage: rule_check.py <out dir> [ctx] [seeds] [new]"""
import json, math, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
out = sys.argv[1]; ctx, seeds, new = (int(a) if len(sys.argv) > i else d for i, a, d in ((2, sys.argv[2] if len(sys.argv) > 2 else 0, 0), (3, sys.argv[3] if len(sys.argv) > 3 else 0, 3), (4, sys.argv[4] if len(sys.argv) > 4 else 0, 384)))
os.makedirs(out, exist_ok=True); dump = out + '/dump.jsonl'; open(dump, 'w').close(); log = out + '/log'; open(log, 'w').close(); S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]
env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0', WM_SPEC_DUMP=dump); pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:ctx] + [E, NL] if ctx else []
ask = lambda w: rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens')[1:-8] + [248068, NL]; made = drafted = acc = 0
with proto.Engine(exe=os.environ.get('EXE', ROOT + '/target/release/strata-wm'), max_context=147456, extra_args=['--no-embed'], env=env, log=log) as en:
    for s in range(seeds):
        for w in ('chat', 'code', 'json', 'math', 'prose', 'tool'): r = en.gen(pre + ask(w), new, f'temperature=1 top_k=20 top_p=0.95 seed={700 + s}')
src = open(ROOT + '/crates/strata-wm/src/serve.rs').read(); g = lambda n: [float(x) for x in re.search(r'const %s: \[f64; \d\] = \[([^\]]*)\]' % n, src).group(1).split(',')]; F, G = g('F'), g('G'); KEEP, MORE = (float(re.search(r'const %s: f64 = ([\d.]+)' % n, src).group(1)) for n in ('KEEP', 'MORE'))
sg = lambda w, f: 1 / (1 + math.exp(-sum(a * b for a, b in zip(w, f)))); lg = lambda p: math.log(max(p, 1e-4) / max(1 - p, 1e-4)); bad = win = n_d = cont = near = 0; ends = {'reach': 0, 'dropped': 0, 'full': 0}; tok = 0.0
for l in open(dump):
    o = json.loads(l); r = 1.0; win += 1; n = len(o['x']); n_d += n; a = 1.0; tok += 1
    for i in range(n):
        q = dict(map(tuple, o['q'][i])); p = dict(map(tuple, o['p'][i])); x = o['x'][i]; m = max(q.values()); f = [1, lg(min(o['c'][i], .9999)), float(i == 0), i / 6]
        if i and (r < MORE - 1e-3 or r * sg(F, f) < KEEP - 1e-3): bad += 1
        r *= sg(G, f + [math.log(max(q.get(x, 1e-9), 1e-9)), float(q.get(x, 0) >= m - 1e-9)]); a *= min(1.0, p.get(x, 0) / max(q.get(x, 1e-9), 1e-9)); tok += a
    ends['full' if n == 7 else 'reach' if r < MORE else 'dropped'] += 1
print(f'{win} windows: {bad} drafts against the rule; {n_d / win:.2f} drafts, {(n_d + ends["dropped"]) / win:.2f} passes, {tok / win:.2f} expected tokens per window; ended by', ends)
