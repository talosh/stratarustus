#!/usr/bin/env python3
"""Protocol checks for `strata-wm --serve` (no GPU-free mock: runs the real engine).
usage: protocol_check.py <prompt.ids> <generate-ids file (512 greedy ids)> -- <engine command ...>
Checks: greedy over the protocol == `generate`; prefix reuse (RESUME) continues bitwise; sampled request;
STOP mid-decode ends with DONE ... cancel; a bad request gives ERR and the engine stays up."""
import subprocess, sys, time

def main():
    i = sys.argv.index('--')
    prompt = [int(x) for x in open(sys.argv[1]).read().replace('\n', ',').split(',') if x.strip()]
    gen = [int(x) for x in open(sys.argv[2]).read().replace('\n', ',').split(',') if x.strip()]
    p = subprocess.Popen(sys.argv[i + 1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def send(s): p.stdin.write(s + '\n'); p.stdin.flush()
    def until_done(stop_after=None):
        toks, other, t0, tf = [], [], time.time(), None
        while True:
            l = p.stdout.readline()
            if not l: raise SystemExit('engine exited')
            l = l.strip()
            if l.startswith('T '):
                toks.append(int(l[2:])); tf = tf or time.time() - t0
                if stop_after and len(toks) == stop_after: send('STOP')
            elif l.startswith('DONE') or l.startswith('ERR'):
                return toks, other, l, tf, time.time() - t0
            else: other.append(l)
    while True:
        l = p.stdout.readline().strip()
        print('<', l)
        if l.startswith('READY'): break
    ids = lambda v: ','.join(map(str, v))
    ok = True
    def check(name, c):
        nonlocal ok; ok &= c; print(('ok  ' if c else 'FAIL'), name)
    t, o, d, tf, tt = until_done(send('GEN 512 ' + ids(prompt)))
    check(f'greedy == generate ({len(t)} tokens, TTFT {tf*1e3:.0f} ms, {(len(t)-1)/(tt-tf):.1f} t/s) {d}', t == gen[:len(t)] and len(t) > 0)
    t, o, d, tf, tt = until_done(send('GEN 64 ' + ids(prompt + gen[:40])))
    check(f'fresh state on a non-extending prompt == generate[40:] ({o[:1]}) {d}', t == gen[40:40 + len(t)] and not any(x.startswith('RESUME') for x in o))
    t2, o, d, tf, tt = until_done(send('GEN 32 ' + ids(prompt + gen[:40] + gen[40:40 + 64])))
    check(f'prefix reuse: RESUME {o[:1]} continues == generate[104:] (TTFT {tf*1e3:.0f} ms) {d}', any(x.startswith('RESUME') for x in o) and t2 == gen[104:104 + len(t2)])
    t, o, d, tf, tt = until_done(send('GEN 128 temperature=0.6 top_p=0.95 top_k=20 seed=1 ' + ids(prompt)))
    check(f'sampled ({len(t)} tokens, {(len(t)-1)/(tt-tf):.1f} t/s) {d}', len(t) > 0 and d.startswith('DONE'))
    t, o, d, tf, tt = (send("GEN 1500 temperature=1.0 seed=3 " + ids(prompt)), until_done(stop_after=20))[1]
    check(f'STOP mid-decode -> cancel ({len(t)} tokens) {d}', ' cancel ' in d)
    t, o, d, tf, tt = until_done(send('GEN 4 bogus=1 1,2'))
    check(f'bad key -> {d}', d.startswith('ERR'))
    t, o, d, tf, tt = until_done(send('GEN 8 ' + ids(prompt)))
    check(f'still up after ERR {d}', t == gen[:len(t)] and len(t) == 8)
    send('QUIT'); p.wait(timeout=60)
    sys.exit(0 if ok else 1)

main()
