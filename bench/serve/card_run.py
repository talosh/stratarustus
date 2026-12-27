# one NemoChonk engine on both RTX 5000s, the same real prompts for each (UR5K-39): OUT=DIR card_run.py EXE TAG LIMIT_S PHASE... (deep adds pieces live grow short)
# DIR/live_jobs.json: [{view_ids, live_ids, rec_ids}, ...] of real compactions (private, not in Git); DIR/uses-start.f32: the experts' uses every run starts from. Stop the service first.
import json,math,os,queue,subprocess,sys,threading,time
S=os.environ['OUT'].rstrip('/')+'/'; M=os.environ.get('MODELS','/mnt/ssd_cache/nemochonk')+'/'; T0=time.time()
exe,TAG,LIMIT,PH=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4:]; END=T0+LIMIT
def log(*a): print('%6.1f'%(time.time()-T0),*a,flush=True)
env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1',WM_NVLINK='0',WM_NEMO_KEEP='/dev/shm/nemo-q8kxl.experts',WM_NEMO_USES=S+'uses-%s.f32'%TAG,WM_BG_WIN_ROWS='0'); env.setdefault('WM_BG_CHUNK','2048')
subprocess.run(['cp',S+'uses-start.f32',S+'uses-%s.f32'%TAG])
p=subprocess.Popen([exe,'--serve','--no-embed','--max-context','196608','--model-name','mistral_nemo',M+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf',M+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf',M+'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf'],
    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(S+'run-%s.err'%TAG,'w'),text=True,env=env,cwd=S); open(S+'try.pid','w').write(str(p.pid))
Q=queue.Queue(); J={}; cv=threading.Condition(); gone=False
def reader():
    global gone
    for l in p.stdout:
        w=l.split(); t=time.time()
        if w and w[0] in('JACK','JP','JT','JDONE','JERR'):
            with cv: J.setdefault(w[1],[]).append((t,w)); cv.notify_all()
        else: Q.put((t,l.rstrip()))
    gone=True; Q.put((time.time(),'ERR engine gone'))
    with cv: cv.notify_all()
threading.Thread(target=reader,daemon=True).start()
def send(s): p.stdin.write(s+'\n'); p.stdin.flush()
def smi(): return [int(x) for x in subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()]
out={'tag':TAG,'gens':{},'jobs':{},'pieces':[],'free':{}}
def save(): json.dump(out,open(S+'run-%s.json'%TAG,'w'))
def free(k): out['free'][k]=smi(); log('free MiB',k,out['free'][k]); save()
SAMPLE='temperature=1 top_k=64 top_p=1 min_p=0.005'
def gen(name,ids,n,keys='logprobs=10',say=True):
    if time.time()>END: log(name,'skipped, no time left'); return None
    send('GEN %d %s %s'%(n,keys,','.join(map(str,ids)))); o=[];lp=[];at=[];res=0;t=time.time()
    while True:
        u,l=Q.get(timeout=420); w=l.split()
        if not w: continue
        if w[0]=='T': o.append(int(w[1])); at.append(u)
        elif w[0]=='LP': lp.append({int(x.split(':')[0]):float(x.split(':')[1]) for x in w[2:]})
        elif w[0]=='RESUME': res=int(w[1])
        elif w[0] in('ERR','DONE'):
            r=dict(ok=w[0]=='DONE',out=o,lp=lp,prompt=len(ids),read=len(ids)-res)
            if r['ok']: r.update(read_ms=float(w[3]),dec_ms=float(w[4]),first_ms=(at[0]-t)*1e3 if at else 0,acc=int(w[6]),dr=int(w[7]),tps=(int(w[1])-1)/max(float(w[4]),1)*1e3)
            out['gens'][name]=r; save()
            if say: log('%-26s'%name,('prompt %d, read %d in %.0f ms (%.0f t/s), %d tokens at %.1f t/s, drafts kept %d of %d'%(r['prompt'],r['read'],r['read_ms'],r['read']/max(r['read_ms'],1)*1e3,len(o),r['tps'],r['acc'],r['dr'])) if r['ok'] else l[:200])
            return r
class Reply:
    """a foreground reply that goes on until it is stopped"""
    def __init__(s,ids,n,seed=7):
        s.at=[];s.done=None;s.t=time.time();s.n=len(ids);s.res=0;s.o=[]; send('GEN %d %s seed=%d logit_bias=2:-100 %s'%(n,SAMPLE,seed,','.join(map(str,ids)))); s.th=threading.Thread(target=s.run,daemon=True); s.th.start()
    def run(s):
        while True:
            u,l=Q.get(timeout=400); w=l.split()
            if not w: continue
            if w[0]=='T': s.at.append(u); s.o.append(int(w[1]))
            elif w[0]=='RESUME': s.res=int(w[1])
            elif w[0] in('DONE','ERR'): s.done=l; return
    def first(s):
        while not s.at and not s.done and time.time()<END: time.sleep(.02)
    def rate(s,a,b): return sum(a<=t<b for t in s.at)/max(b-a,.01)
    def stop(s): send('STOP'); s.th.join(40); return s.done or 'no end'
def wait(j,limit):
    end=min(time.time()+limit,END); ok=lambda: any(x[1][0] in('JDONE','JERR') for x in J.get(j,[]))
    with cv:
        while not ok() and not gone and time.time()<end: cv.wait(.3)
    return ok()
BAN='logit_bias=34:-100,9:-100'
def job(name,ids,seed,reply=None,limit=140):
    a=time.time(); send('JOB %s gen 6144 temperature=0.6 top_p=0.95 top_k=20 seed=%d %s %s'%(name,seed,BAN,','.join(map(str,ids)))); ok=wait(name,limit); e=J.get(name,[]); k=[x for x in e if x[1][0]=='JT']; ack=next((x[1] for x in e if x[1][0]=='JACK'),None)
    r=dict(ok=ok,held=int(ack[3]) if ack and len(ack)>3 else 0,prompt=len(ids),first=k[0][0]-a if k else None,total=(e[-1][0] if e else time.time())-a,tokens=[int(x[1][2]) for x in k],end=' '.join(e[-1][1]) if e else 'nothing',fg=reply.rate(a,e[-1][0]) if reply and e else None,free=smi())
    r['write_tps']=(len(k)-1)/max(k[-1][0]-k[0][0],.01) if len(k)>1 else 0
    log(name,'held',r['held'],'of',r['prompt'],'| first token after %.1f s, all %.1f s, %d tokens at %.0f t/s |'%(r['first'] or 0,r['total'],len(k),r['write_tps']),r['end'][:50],'| reply beside it %s t/s'%('%.0f'%r['fg'] if r['fg'] else '-'),'| free MiB',r['free']); out['jobs'][name]=r; save()
try:
    while True:
        u,l=Q.get(timeout=420)
        if l.startswith('READY'): break
        if l.startswith('ERR'): raise SystemExit('engine: '+l[:200])
    log(TAG,'READY'); free('loaded'); jobs=json.load(open(S+'live_jobs.json')); A,B=jobs[-1],jobs[0]; V=A['view_ids']; X=B['rec_ids'][5:]; send('JSHARE 0.5'); tail=[]
    if 'short' in PH:
        for i in (1,2): gen('short%d'%i,B['view_ids'][:24000],96); gen('other',X[:300],4,say=False)
    if 'deep' in PH:
        gen('deep-greedy',V,96); free('deep')
        for s in (1,2,3): gen('deep-sampled%d'%s,V,400,SAMPLE+' seed=%d logit_bias=2:-100'%s)
    if 'adds' in PH:
        at=0; tail=[]
        for k in (128,256,512,1024,2048,4096,256,1024,4096):
            r=gen('add%d%s'%(k,'b' if 'add%d'%k in out['gens'] else ''),V+tail+X[at:at+k],48,'')
            if not r: break
            tail+=X[at:at+k]+r['out']; at+=k
    if 'pieces' in PH and time.time()<END-60:
        r=Reply(V+tail,7000); r.first(); time.sleep(5); log('reply alone %.0f t/s'%r.rate(r.at[0]+.5,time.time())); out['alone']=r.rate(r.at[0]+.5,time.time())
        for i,c in enumerate((1024,2048,4096,4096,2048,1024)):
            n='p%d'%i; a=time.time(); send('JOB %s prefill chunk=%d %s'%(n,c,','.join(map(str,X)))); time.sleep(6); b=time.time(); e=[x for x in J.get(n,[]) if x[1][0]=='JP']; ack=next((x for x in J.get(n,[]) if x[1][0]=='JACK'),None); err=[x for x in J.get(n,[]) if x[1][0]=='JERR']
            got=int(e[-1][1][2])-(int(ack[1][3]) if len(ack[1])>3 else 0) if e and ack else 0; g=[y-x for x,y in zip([t for t in r.at if a<=t<b],[t for t in r.at if a<=t<b][1:])]; v=dict(chunk=c,tokens=got,s=b-a,fg=r.rate(a,b),gap=max(g or [0])); out['pieces'].append(v)
            log('pieces of %d: %d tokens in %.1f s (%.0f t/s) beside a reply at %.0f t/s, longest gap %.0f ms'%(c,got,b-a,got/(b-a),v['fg'],v['gap']*1e3),err[:1]); send('JSTOP '+n); wait(n,10); time.sleep(.5)
        log('reply',r.stop()[:80]); free('after pieces')
    if 'live' in PH and time.time()<END-60:
        r=Reply(V,9000); r.first(); job('scA1',A['live_ids'],1,r); log('reply',r.stop()[:80]); job('scA2',A['live_ids'],2); job('scB1',B['live_ids'],3); free('after live')
    if 'grow' in PH and time.time()<END-40:
        G=V+A['rec_ids'][5:]+X; G=G[:150000]; gen('to150K',G,48); free('150K'); G2=(V+A['rec_ids'][5:]+X)[:191000]; gen('to191K',G2,48); free('191K'); gen('deepest',G2,300,SAMPLE+' seed=1 logit_bias=2:-100')
        n='g1'; send('JOB %s prefill %s'%(n,','.join(map(str,B['rec_ids'])))); wait(n,60); e=J.get(n,[]); log('a second conversation of %d beside it:'%len(B['rec_ids']),' '.join(e[-1][1])[:80] if e else 'nothing'); free('191K and a second one'); gen('deepest again',G2,64,SAMPLE+' seed=2 logit_bias=2:-100'); gen('back to V',V,32,''); free('end')
finally:
    save()
    try: send('QUIT'); p.wait(20)
    except Exception: p.kill()
    log('ended, engine exit',p.poll())
