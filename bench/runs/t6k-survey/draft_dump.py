#!/usr/bin/env python3
"""Record p and q of long draft chains on sampled workloads. usage: dump.py <out.jsonl> <ctx> <mtp_min> <depth> [seeds] [new]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
out, n, mn, dep = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 2; new = int(sys.argv[6]) if len(sys.argv) > 6 else 384
S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]
if os.path.exists(out): os.remove(out)
env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0', WM_SPEC_DUMP=os.path.abspath(out))
pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:n] + [E, NL] if n else []
with proto.Engine(exe=ROOT + '/target/release/strata-wm', max_context=147456, extra_args=['--no-embed'], env=env, log=out + '.log') as en:
    if n: en.gen(pre + rd('/nvme/stratarustus-data/rtx2-runs/wl/chat.tokens'), 2, '')
    for s in range(seeds):
        for w in 'chat code json math prose tool'.split():
            open(out, 'a').write('{"wl":"%s","seed":%d}\n' % (w, 900 + s)); r = en.gen(pre + rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens'), new, f'temperature=1 top_k=20 top_p=0.95 mtp_min={mn} mtp_depth={dep} seed={900 + s}'); print(w, r['done'][:7], flush=True)
