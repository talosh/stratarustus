#!/usr/bin/env python3
"""Cost of a window by its row count: every window forced to k drafts. usage: rowcost.py <ctx> [new] [ENV=..]"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
n = int(sys.argv[1]); new = int(sys.argv[2]) if len(sys.argv) > 2 else 160
S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]
env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0', WM_SERVE_PROF='1', **dict(x.split('=', 1) for x in sys.argv[3:]))
pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:n] + [E, NL] if n else []; log = f'rowcost{n}.log'; open(log, 'w').close(); R = {}
with proto.Engine(exe=os.environ.get('EXE', ROOT + '/target/release/strata-wm'), max_context=147456, extra_args=['--no-embed'], env=env, log=log) as en:
    en.gen(pre + rd('/nvme/stratarustus-data/rtx2-runs/wl/chat.tokens'), 2, '')
    for s in range(2):
        for k in (1, 2, 3, 4, 5, 6, 7) if s == 0 else (7, 6, 5, 4, 3, 2, 1):
            for w in ('chat', 'code', 'prose'):
                en.log_tail(); r = en.gen(pre + rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens'), new, f'temperature=1 top_k=20 top_p=0.95 mtp_min=0 mtp_depth={k} seed={40 + s}'); t = ''.join(en.log_tail())
                m = re.search(r'steps: (\d+) tokens in ([\d.]+) ms; (\d+) windows, us each: stage (\d+) launch (\d+) wait (\d+) accept (\d+); (\d+) drafter passes: stage (\d+) launch (\d+) wait (\d+)', t); g = [float(x) for x in m.groups()]
                R.setdefault(k, []).append(g)
print(f'context {n}: k drafts | ms per window: all, forward (stage+launch+wait), drafter; per drafter pass'); out = {}
for k, v in sorted(R.items()):
    W = sum(g[2] for g in v); al = sum(g[1] for g in v) / W; f = sum((g[3] + g[4] + g[5]) * g[2] for g in v) / W / 1e3; dr = sum(sum(g[8:11]) * g[7] for g in v) / W / 1e3; P = sum(g[7] for g in v)
    out[k] = [al, f, dr, dr * W / P]; print(f'  {k}: {al:6.2f} {f:6.2f} {dr:5.2f} {dr * W / P:5.2f}')
json.dump(out, open(f'rowcost{n}.json', 'w'))
