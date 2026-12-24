"""All kernels of the decode windows with T rows on card 0: time per window, launches, blocks, block threads. usage: decode_rank.py <sqlite> <T>"""
import sqlite3, sys, collections, statistics as st
c = sqlite3.connect(sys.argv[1]); T = int(sys.argv[2]); n = dict(c.execute('select id,value from StringIds'))
last = max(e for e, x in c.execute('select end,shortName from CUPTI_ACTIVITY_KIND_KERNEL') if n[x] == 'gr_norm_rows_k')
r = [(s, e, n[x], gx * gy * gz, b) for s, e, x, gx, gy, gz, b in c.execute('select start,end,shortName,gridX,gridY,gridZ,blockX*blockY from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=0 and start>? order by start', (last,))]
i = [k for k, x in enumerate(r) if x[2] == 'expand_streams_k']; A = collections.defaultdict(list); N = 0; W = []
for a, b in zip(i, i[1:]):
    w = r[a:b]; g = [k for k, x in enumerate(w) if x[2] == 'gdn_win_k']; q = [x for x in w if x[2] == 'attn_sel_combine_k' ]
    if len(g) != 30 or w[0][3] % T: continue
    t = [x[3] for x in w if x[2] in ('qsa_topk2_k', 'topk3_k')]
    if not t or t[0] != T: continue
    z = max(k for k, x in enumerate(w) if x[2] in ('copy_k', 'add_inject_rows_k') and k < g[-1] + 80); w = w[:z + 1]
    if any(y[0] - x[1] > 3e5 for x, y in zip(w, w[1:])): continue
    N += 1; W.append((max(x[1] for x in w) - w[0][0]) / 1e3)
    for s, e, x, bl, th in w: A[(x, bl, th)].append((e - s) / 1e3)
tot = sum(map(sum, A.values())) / N; print(f'{sys.argv[1]} T={T}: {N} windows, {st.median(W):.0f} us from first to last layer, {tot:.0f} us of kernel time')
for (x, bl, th), v in sorted(A.items(), key=lambda z: -sum(z[1]))[:int(sys.argv[3]) if len(sys.argv) > 3 else 34]:
    print(f'  {x:26} {bl:5d} blocks x {th:4d}  {len(v) / N:5.1f} per window x {st.median(v):6.1f} us = {sum(v) / N:6.0f} us  {100 * sum(v) / N / tot:4.1f}%{"   < 72 blocks" if bl < 72 else ""}')
