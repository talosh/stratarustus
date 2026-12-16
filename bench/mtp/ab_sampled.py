# ab.py <out> <sample|greedy> <seeds> name=env,env ... : one process per arm and round (A B B A), same seeds: same texts; opts via name=ENV..:opts
import sys, os, json, math, subprocess
out, samp, seeds = sys.argv[1], sys.argv[2], sys.argv[3]; arms = [a.split('=', 1) for a in sys.argv[4:]]
exe = os.environ.get('EXE', 'target/t28/w'); WL = os.environ.get('WLD', '/nvme/stratarustus-data/rtx2-runs/wl'); extra = os.environ.get('XARGS', '').split()
R = {n: [] for n, _ in arms}
for r, order in enumerate((arms, arms[::-1])):
    for n, env in order:
        env, _, opts = env.partition(':'); d = f'{out}/{n}-{r}'
        subprocess.run([sys.executable, 'bench/mtp/sampled.py', WL, d, '--exe', exe, '--sample', samp, '--seeds', seeds, '--env', env, '--cfg', 'x:' + opts, *extra], check=True, stdout=subprocess.DEVNULL)
        R[n].append(json.load(open(d + '/rows.json'))['rows'])
key = lambda rows: [(x['wl'], x['seed'], x['made'], x['acc'], x['drafted']) for x in sorted(rows, key=lambda x: (x['wl'], x['seed']))]
n0 = arms[0][0]; wls = sorted({x['wl'] for x in R[n0][0]})
tps = lambda rows, w: sum(x['made'] for x in rows if x['wl'] == w) / sum(x['ms'] for x in rows if x['wl'] == w) * 1e3
print('t/s'.ljust(10) + ''.join(f'{n:>18}' for n, _ in arms))
g = {n: [] for n, _ in arms}
for w in wls:
    l = w.ljust(10)
    for n, _ in arms: v = tps(R[n][0] + R[n][1], w); g[n].append(v); l += f'{v:10.1f} {100 * (v / g[n0][-1] - 1):+6.1f}%'
    print(l)
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
print('geomean'.ljust(10) + ''.join(f'{gm(g[n]):10.1f} {100 * (gm(g[n]) / gm(g[n0]) - 1):+6.1f}%' for n, _ in arms))
for n, _ in arms: print(n, 'rounds', ['%.1f' % gm([tps(x, w) for w in wls]) for x in R[n]], 'same texts as', n0, all(key(x) == key(R[n0][0]) for x in R[n]))
