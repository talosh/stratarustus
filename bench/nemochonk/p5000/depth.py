# reads one conversation deeper and deeper, a sampled reply at each depth. depth.py ENGINE CASE DEPTHS OUT [ENV=V ..]
import json,os,queue,subprocess,sys,threading,time
S=os.path.dirname(os.path.abspath(__file__))+'/'; MD='/mnt/ssd_cache/nemochonk/'; T0=time.time(); exe,case,depths,OUT=sys.argv[1:5]
def log(*a): print('%6.1f'%(time.time()-T0),*a,flush=True)
subprocess.run(['cp','/home/agent/stratarustus-nemo/serve/uses.f32',S+'uses-test.f32'],check=True)
env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1',WM_NVLINK='0',WM_NEMO_KEEP='/dev/shm/nemo-q8kxl.experts',WM_NEMO_USES=S+'uses-test.f32',WM_BG_WIN_ROWS='0',WM_BG_CHUNK='16384')
env.update(a.split('=',1) for a in sys.argv[5:])
p=subprocess.Popen([exe,'--serve','--no-embed','--max-context','196608','--model-name','mistral_nemo',MD+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf',MD+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf',MD+'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(S+OUT+'.err','w'),text=True,env=env,cwd=S)
Q=queue.Queue()
def rd():
    for l in p.stdout: Q.put(l.split())
    Q.put(['ERR','gone'])
threading.Thread(target=rd,daemon=True).start()
def ask(ids,n,seed):
    t=time.time(); held=0; first=0; o=[]; p.stdin.write('GEN %d temperature=1 top_k=64 min_p=0.005 seed=%d logit_bias=2:-100 %s\n'%(n,seed,','.join(map(str,ids)))); p.stdin.flush()
    while True:
        w=Q.get(timeout=1500)
        if not w: continue
        if w[0]=='RESUME': held=int(w[1])
        elif w[0]=='T': first=first or time.time()-t; o.append(int(w[1]))
        elif w[0]=='ERR': raise SystemExit(' '.join(w)[:300])
        elif w[0]=='DONE': return dict(out=o,first=first,s=time.time()-t,end=' '.join(w),held=held,prompt=len(ids))
try:
    while True:
        w=Q.get(timeout=900)
        if w and w[0]=='READY': break
        if w and w[0] in('ERR',): raise SystemExit(' '.join(w))
    log('ready',' '.join(w)[:200]); ids=next(j for j in json.load(open(S+'../../ur5k47/raw/jobs.json')) if j['case']==case)['view_ids']
    for d in map(int,depths.split(',')):
        r=ask(ids[:d],300,7); new=d-r['held']; rd_s=float(r['end'].split()[3])/1e3; w=r['end'].split(); n=len(r['out'])
        log('depth %6d: read %6d new in %6.1f s = %5.0f t/s | reply %d tokens %.1f t/s, drafts %s/%s | %s'%(d,new,rd_s,new/max(rd_s,.001),n,(n-1)/max(float(w[4]),1)*1e3,w[6],w[7],w[5]))
        open(S+OUT+'.jsonl','a').write(json.dumps(dict(exe=os.path.basename(exe),case=case,depth=d,args=sys.argv[5:],**r))+'\n')
        for k in range(1,int(os.environ.get('REPS','1'))):   # more replies to the same prompt
            r=ask(ids[:d],300,7+k); w=r['end'].split(); n=len(r['out'])
            log('  reply %d tokens %.1f t/s, drafts %s/%s'%(n,(n-1)/max(float(w[4]),1)*1e3,w[6],w[7]))
            open(S+OUT+'.jsonl','a').write(json.dumps(dict(exe=os.path.basename(exe),case=case,depth=d,args=sys.argv[5:],**r))+'\n')
finally:
    try: p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(240)
    except Exception: p.kill(); p.wait()
    log('engine ended',p.returncode)
