"""runan.py <server.log> <engine.log>: one run's compaction / re-read / speed summary."""
import re,sys,statistics as S,collections
srv,eng=sys.argv[1],sys.argv[2]
# engine: how each request was served; the request after each background prefill
c=collections.Counter(); after=collections.Counter(); held=None; fresh_big=0; tok_fresh=0; anchor=0
mem=[]; promo=collections.Counter()
for l in open(eng,errors='replace'):
    m=re.search(r'\[bg\] job sc\d+p\d+ (?:length|stop|cancel)[^,]*, (\d+) held',l)
    if m: held=int(m[1]); continue
    m=re.search(r'GEN prompt (\d+) .* resident (\d+) common (\d+) -> (\w+)',l)
    if m:
        p,r,cm,k=int(m[1]),int(m[2]),int(m[3]),m[4]; c[k]+=1
        if k=='fresh' and p>8000 and cm>4000: fresh_big+=1; tok_fresh+=p
        if held is not None: after[k]+=1; held=None
    m=re.search(r'session \d+ created: (\d+) / (\d+) MiB',l)
    if m: mem.append((int(m[1]),int(m[2])))
    if 'could not be promoted' in l: promo['adopted, not promoted']+=1
    if 'free MiB' in l and 'need' in l: promo['refused for memory']+=1
print("engine served:",dict(c)); print("request after a background prefill:",dict(after))
print(f"fresh reads >8K sharing >4K: {fresh_big} ({tok_fresh} tokens)"); print("bg session MiB/card:",mem[:3],"...",len(mem),"sessions"); print(dict(promo))
# server: compactions, urgent, waits, decode by phase
state=None; prompt=0; rows=[]; ev=collections.Counter(); dur=[]
for l in open(srv,errors='replace'):
    if '[seamless]' in l:
        for k in ('planned','DONE','urgent at','failed','waiting for this job','pace:'):
            if k in l: ev[k]+=1
        m=re.search(r'#\d+ (COMPACTING|REBUILDING|CATCHING_UP)',l)
        if m: state=m[1]
        m=re.search(r'DONE in ([\d.]+) s',l)
        if m: dur.append(float(m[1]))
        if 'DONE' in l or 'failed' in l: state=None
    m=re.search(r'reading the prompt: ([\d,]+) of ([\d,]+) tokens',l)
    if m: prompt=int(m[2].replace(',',''))
    m=re.search(r'done: (\d+) tokens in (\d+) s \(([\d.]+) tok/s\) \(stop',l)
    if m and int(m[1])>=30: rows.append((state,prompt,float(m[3])))
print("seamless events:",dict(ev)); 
if dur: print(f"compaction s: median {S.median(dur):.0f} max {max(dur):.0f}")
for st in (None,'COMPACTING','REBUILDING','CATCHING_UP'):
    xs=[r[2] for r in rows if r[0]==st]
    if xs: print(f"decode {str(st):12s} n={len(xs):4d} median {S.median(xs):6.1f} p10 {sorted(xs)[len(xs)//10]:6.1f}")
for lo in range(20000,150000,20000):
    xs=[r[2] for r in rows if lo<=r[1]<lo+20000]
    if xs: print(f"  prompt {lo//1000:3d}-{lo//1000+20}K n={len(xs):4d} decode median {S.median(xs):6.1f} min {min(xs):6.1f}")
