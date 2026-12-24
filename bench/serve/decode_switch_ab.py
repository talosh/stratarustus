#!/usr/bin/env python3
"""Quick A/B of engine switches: two engines cannot share the cards, so arms alternate as separate processes. Replies sampled at T 1, exact verification.
Environment: WL (workloads), NEW (tokens per reply), EXE=.. inside an arm for another binary; writes abprobe.log in the current directory.
usage: decode_switch_ab.py <ctx> <rounds> 'A=..' 'B=..' ...  ('-' = no switch)"""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE); import proto
n, rounds, arms = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]
pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:n] + [E, NL] if n else []; W = os.environ.get('WL', 'chat,code,json,math,prose').split(','); new = int(os.environ.get('NEW', '256')); R = {}; T = {}
order = [a for r in range(rounds) for a in (arms if r % 2 == 0 else arms[::-1])]
for a in order:
    ev = {} if a == '-' else dict(x.split('=', 1) for x in a.split()); exe = ev.pop('EXE', ROOT + '/target/release/strata-wm')
    env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0', WM_SERVE_PROF='1', **ev); log = 'abprobe.log'; open(log, 'w').close()
    with proto.Engine(exe=exe, max_context=147456, extra_args=['--no-embed'], env=env, log=log) as en:
        en.gen(pre + rd('/nvme/stratarustus-data/rtx2-runs/wl/chat.tokens'), 32, '')
        for s in range(2):
            for w in W:
                en.log_tail(); r = en.gen(pre + rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens'), new, f'temperature=1 top_k=20 top_p=0.95 seed={70 + s}'); t = ''.join(en.log_tail())
                g = [float(x) for x in re.search(r'steps: (\d+) tokens in ([\d.]+) ms; (\d+) windows, us each: stage (\d+) launch (\d+) wait (\d+) accept (\d+); (\d+) drafter passes: stage (\d+) launch (\d+) wait (\d+)', t).groups()]
                R.setdefault(a, []).append((w, s, float(r['done'][3]), int(r['done'][0]), g)); T.setdefault((w, s), {}).setdefault(a, tuple(r['tokens']))
    x = R[a][-2 * len(W):]; print(f'  run {a}: {1e3 * sum(y[3] for y in x) / sum(y[2] for y in x):.1f} t/s', flush=True)
for a in arms:
    v = R[a]; made = sum(x[3] for x in v); ms = sum(x[2] for x in v); G = [x[4] for x in v]; Wn = sum(g[2] for g in G); P = sum(g[7] for g in G)
    print(f'{a:32} {1e3 * made / ms:7.2f} t/s | window: stage {sum(g[3] * g[2] for g in G) / Wn:4.0f} launch {sum(g[4] * g[2] for g in G) / Wn:4.0f} wait {sum(g[5] * g[2] for g in G) / Wn:5.0f} | drafter pass: stage {sum(g[8] * g[7] for g in G) / P:3.0f} launch {sum(g[9] * g[7] for g in G) / P:4.0f} wait {sum(g[10] * g[7] for g in G) / P:4.0f} us')
b = {(x[0], x[1], i): x[2] for i, x in enumerate(R[arms[0]])}
for a in arms[1:]:
    d = [b[(x[0], x[1], i)] / x[2] - 1 for i, x in enumerate(R[a])]; same = all(len(set(map(str, v.values()))) == 1 for v in T.values()); print(f'{a}: {100 * sum(d) / len(d):+.2f}% over {arms[0]} (paired, n={len(d)}); same tokens: {same}')
