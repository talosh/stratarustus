#!/usr/bin/env python3
"""T110: tokens per second with the fitted stop rule against the plain cut (0.9, 5 drafts), requests interleaved in one engine; texts differ between the arms
(other draws), so the interval comes from a bootstrap over (workload, seed). usage: rule_ab.py <out.json> [ctx] [seeds] [new] [first seed]"""
import json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
a = sys.argv + [None] * 6; out, ctx, seeds, new, s0 = a[1], int(a[2] or 0), int(a[3] or 12), int(a[4] or 256), int(a[5] or 5000); S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]
env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0', **dict(x.split('=', 1) for x in os.environ.get('ENVS', '').split())); pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:ctx] + [E, NL] if ctx else []
ask = lambda w: rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens')[1:-8] + [248068, NL]; WL = ('chat', 'code', 'json', 'math', 'prose', 'tool'); ARMS = {'rule': '', 'plain': ' mtp_min=0.9 mtp_depth=5'}; R = {k: {} for k in ARMS}; log = out + '.log'; open(log, 'w').close()
with proto.Engine(exe=os.environ.get('EXE', ROOT + '/target/release/strata-wm'), max_context=147456, extra_args=['--no-embed'], env=env, log=log) as en:
    en.gen(pre + ask('chat'), 32, 'temperature=1 top_k=20 top_p=0.95 seed=1')
    for s in range(seeds):
        for i, w in enumerate(WL):
            for arm in (list(ARMS) if (s + i) % 2 == 0 else list(ARMS)[::-1]):
                r = en.gen(pre + ask(w), new, f'temperature=1 top_k=20 top_p=0.95 seed={s0 + s}{ARMS[arm]}'); d = r['done']; R[arm][f'{w}/{s}'] = [int(d[0]), float(d[3]), d[4], int(d[5]), int(d[6])]
json.dump(dict(ctx=ctx, new=new, env={k: v for k, v in env.items() if k.startswith('WM_')}, runs=R), open(out, 'w'))

def stat(keys):   # geometric mean over workloads of tokens per ms, one arm over the other
    v = 1.0
    for w in WL:
        k = [x for x in keys if x.startswith(w + '/')]; f = lambda arm: sum(R[arm][x][0] for x in k) / sum(R[arm][x][1] for x in k); v *= f('rule') / f('plain')
    return v ** (1 / len(WL))
rng = random.Random(1); B = sorted(stat([f'{w}/{rng.randrange(seeds)}' for w in WL for _ in range(seeds)]) for _ in range(2000)); T = lambda arm, j: sum(v[j] for v in R[arm].values())
for arm in ARMS: print(f'{arm:6} {1e3 * T(arm, 0) / T(arm, 1):6.1f} t/s, {T(arm, 0)} tokens in {len(R[arm])} replies, drafts kept {T(arm, 3)} of {T(arm, 4)}')
print(f'context {ctx}: rule against plain {100 * (stat(list(R["rule"])) - 1):+.2f}% (geometric mean of workloads), 95% {100 * (B[50] - 1):+.1f} .. {100 * (B[1949] - 1):+.1f}%'); print('  ' + '  '.join(f"{w} {100 * (sum(R['rule'][f'{w}/{s}'][0] for s in range(seeds)) / sum(R['rule'][f'{w}/{s}'][1] for s in range(seeds)) / (sum(R['plain'][f'{w}/{s}'][0] for s in range(seeds)) / sum(R['plain'][f'{w}/{s}'][1] for s in range(seeds))) - 1):+.1f}%" for w in WL))
