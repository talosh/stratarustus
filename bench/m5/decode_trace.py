#!/usr/bin/env python3
"""nsys trace of one sampled reply behind a long text. Writes <tag>.sqlite into the current directory (read it with decode_rank.py).
usage: decode_trace.py <tag> <ctx> <workload> <new> <node|graph> [ENV=.. ...]"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
tag, n, w, new, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
here = os.getcwd(); S, E, NL, USER = 248045, 248046, 198, 846
rd = lambda p: [int(x) for x in open(p).read().split(',')]
exe = os.environ.get('EXE', ROOT + '/target/release/strata-wm'); wrap = f'{here}/{tag}.sh'
open(wrap, 'w').write(f'#!/bin/bash\nexec nsys profile -t cuda --cuda-graph-trace={mode} -o {here}/{tag} --force-overwrite true {exe} "$@"\n'); os.chmod(wrap, 0o755)
env = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SERVE_PROF='1', WM_SPEC_LENIENT='0', WM_PROFILE_DECODE='1', **dict(x.split('=', 1) for x in sys.argv[6:]))
pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:n] + [E, NL] if n else []
with proto.Engine(exe=wrap, max_context=147456, extra_args=['--no-embed'], env=env, log=f'{here}/{tag}.log') as en:
    r = en.gen(pre + rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens'), new, 'temperature=1 top_k=20 top_p=0.95 seed=500'); print(r['done'])
print(open(f'{here}/{tag}.log').read()[-900:])
for f in (f'{here}/{tag}.sqlite',):
    if os.path.exists(f): os.remove(f)
subprocess.run(['nsys', 'export', '--type', 'sqlite', '-o', f'{here}/{tag}.sqlite', f'{here}/{tag}.nsys-rep'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(os.path.getsize(f'{here}/{tag}.sqlite') >> 20, 'MB')
