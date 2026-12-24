#!/usr/bin/env python3
"""T109: sampled replies with the model's and the MTP drafter's distributions, then the vectors a DFlash2 drafter reads, for every reply.
usage: collect.py <out dir> <ctx> <seeds> <new> [workloads]   (MD, GPU_LOCK set; writes windows.jsonl, replies.json, taps.bin; THINK=1: thinking on; SAMPLING: other settings; TAPS=0: no input vectors)"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT + '/bench/serve'); import proto
out, n, seeds, new = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); wl = (sys.argv[5] if len(sys.argv) > 5 else 'chat,code,json,math,prose,tool').split(','); os.makedirs(out, exist_ok=True); out = os.path.abspath(out)
S, E, NL, USER = 248045, 248046, 198, 846; rd = lambda p: [int(x) for x in open(p).read().split(',')]; exe = os.environ.get('EXE', ROOT + '/target/release/strata-wm')
for f in ('windows.jsonl', 'taps.bin'):
    if os.path.exists(f'{out}/{f}'): os.remove(f'{out}/{f}')
SAMPLING = os.environ.get('SAMPLING', 'temperature=1 top_k=20 top_p=0.95')
def ask(w):
    # the workload files hold the empty thinking block as plain text, and a stray first token: the server sends special tokens
    q = rd(f'/nvme/stratarustus-data/rtx2-runs/wl/{w}.tokens'); assert q[0] == 2 and q[-8:] == [13314, 741, 29, 271, 510, 26003, 29, 271], q[-8:]
    return q[1:-8] + ([248068, NL] if os.environ.get('THINK') == '1' else [248068, 271, 248069, 271])
base = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1,2', LD_LIBRARY_PATH='/usr/local/cuda-12.9/lib64', WM_SPEC_LENIENT='0')
pre = [S, USER, NL] + rd('/nvme/stratarustus-data/ctx/src/src-128k.tokens')[:n] + [E, NL] if n else []; R = []
with proto.Engine(exe=exe, max_context=147456, extra_args=['--no-embed'], env=dict(base, WM_SPEC_DUMP=out + '/windows.jsonl'), log=out + '/log1') as en:
    if n: en.gen(pre + rd('/nvme/stratarustus-data/rtx2-runs/wl/chat.tokens'), 2, '')
    for s in range(seeds):
        for w in wl:
            open(out + '/windows.jsonl', 'a').write('{"wl":"%s","seed":%d}\n' % (w, 900 + s)); q = ask(w)
            r = en.gen(pre + q, new, f'{SAMPLING} mtp_min=0 mtp_depth=7 seed={900 + s}'); R.append(dict(wl=w, seed=900 + s, prompt=pre + q, reply=list(r['tokens'])))
json.dump(R, open(out + '/replies.json', 'w')); print(len(R), 'replies', sum(len(r['reply']) for r in R), 'tokens')
if os.environ.get('TAPS') == '0': sys.exit()
with proto.Engine(exe=exe, max_context=147456, extra_args=['--no-embed'], env=dict(base, WM_TAP_DUMP=out + '/taps.bin', WM_TAP_LAST=str(2060 + new)), log=out + '/log2') as en:
    for r in R: en.gen([S] + rd('/nvme/stratarustus-data/rtx2-runs/wl/entropy.tokens')[1:40], 1, '') if n else None; en.gen(r['prompt'] + r['reply'] + [NL, NL], 1, '')
print('taps', os.path.getsize(out + '/taps.bin') >> 20, 'MiB')
