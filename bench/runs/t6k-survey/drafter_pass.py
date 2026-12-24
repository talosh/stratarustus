"""One drafter pass on card 0 (median over passes): start offset, length and wait before each operation. usage: pass.py <sqlite>"""
import sqlite3, sys, collections, statistics as st
c = sqlite3.connect(sys.argv[1]); n = dict(c.execute('select id,value from StringIds'))
last = max(e for e, x in c.execute('select end,shortName from CUPTI_ACTIVITY_KIND_KERNEL') if n[x] == 'gr_norm_rows_k')
ev = {}
for d in (0, 1):
    K = [(s, e, n[x]) for s, e, x in c.execute('select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and start>?', (d, last))]
    M = [(s, e, {1: 'h2d', 2: 'd2h', 8: 'd2d', 10: 'p2p'}.get(k, f'copy{k}')) for s, e, k in c.execute('select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and start>?', (d, last))]
    ev[d] = sorted(K + M)
A = ev[0]; at = [i for i, x in enumerate(A) if x[2] == 'q8_planes_gather_k']
seqs = collections.Counter(); P = collections.defaultdict(list)
for a, b in zip(at, at[1:]):
    w = A[a:b]
    if w[-1][1] - w[0][0] > 3e6: continue
    cut = next((i for i, x in enumerate(w) if x[2] in ('expand_streams_k', 'gdn_replay_k')), len(w)); w = w[:cut]
    key = tuple(x[2] for x in w); seqs[key] += 1; P[key].append(w)
key, cnt = seqs.most_common(1)[0]; print(cnt, 'passes of', sum(seqs.values()), 'have this sequence')
W = P[key]; busy = 0; prev = None
for i, name in enumerate(key):
    s = st.median((w[i][0] - w[0][0]) / 1e3 for w in W); l = st.median((w[i][1] - w[i][0]) / 1e3 for w in W)
    gap = st.median((w[i][0] - max(x[1] for x in w[:i])) / 1e3 for w in W) if i else 0
    busy += l; print(f'{s:7.1f}  {l:6.1f}  wait {gap:6.1f}  {name}')
print(f'pass {st.median((w[-1][1] - w[0][0]) / 1e3 for w in W):.0f} us, kernels and copies {busy:.0f}')
