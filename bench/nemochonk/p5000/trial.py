# trial.py ENGINE CASE DEPTHS ARMS PAIRS [ENV=V ..]: two or more ways (WM_TRIAL) in turn within one load. At each depth PAIRS replies a way (300 tokens; REPLY=n), same prompt and seeds;
# READ=n: also PAIRS additions of n tokens a way, read behind the same conversation
import json,os,queue,subprocess,sys,threading,time
S=os.path.dirname(os.path.abspath(__file__))+'/'; MD='/mnt/ssd_cache/nemochonk/'; T0=time.time(); exe,case,depths,arms,pairs=sys.argv[1:6]; arms=[int(a) for a in arms.split(',')]; pairs=int(pairs)
def log(*a): print('%6.1f'%(time.time()-T0),*a,flush=True)
way='/dev/shm/wm-trial'
def arm(a): open(way,'w').write(str(a))
arm(arms[0]); subprocess.run(['cp','/home/agent/stratarustus-nemo/serve/uses.f32',S+'uses-test.f32'],check=True); READ=int(os.environ.get('READ',0)); REPLY=int(os.environ.get('REPLY',300))
env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1',WM_NVLINK='0',WM_NEMO_KEEP='/dev/shm/nemo-q8kxl.experts',WM_NEMO_USES=S+'uses-test.f32',WM_BG_WIN_ROWS='0',WM_BG_CHUNK='16384',WM_TRIAL=way,WM_COPY=os.environ.get('WM_COPY','0'))
env.update(a.split('=',1) for a in sys.argv[6:])
p=subprocess.Popen([exe,'--serve','--no-embed','--max-context','196608','--model-name','mistral_nemo',MD+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf',MD+'NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf',MD+'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(S+'trial.err','w'),text=True,env=env,bufsize=1)
Q=queue.Queue()
def rd():
    for l in p.stdout: Q.put(l.split())
    Q.put(['ERR','gone'])
threading.Thread(target=rd,daemon=True).start()
def ask(ids,n,seed):
    held=0; o=[]; p.stdin.write('GEN %d temperature=1 top_k=64 min_p=0.005 seed=%d logit_bias=2:-100 %s\n'%(n,seed,','.join(map(str,ids)))); p.stdin.flush()
    while True:
        w=Q.get(timeout=1500)
        if not w: continue
        if w[0]=='RESUME': held=int(w[1])
        elif w[0]=='T': o.append(int(w[1]))
        elif w[0]=='ERR': raise SystemExit(' '.join(w)[:300]+'\n'+open(S+'trial.err').read()[-800:])
        elif w[0]=='DONE': return dict(n=len(o),ms=float(w[4]),read_ms=float(w[3]),held=held,acc=int(w[6]),off=int(w[7]),out=o)
R=[]; A=[]
try:
    while Q.get(timeout=900)[0]!='READY': pass
    J={j['case']:j['view_ids'] for j in json.load(open(S+'../../ur5k47/raw/jobs.json'))}; ids=J[case]; other=[x for x in J['A' if case!='A' else 'B'] if x>20]; log('ready')
    for d in map(int,depths.split(',')):
        arm(arms[0]); r=ask(ids[:d],8,1); log('depth %d: read %d new in %.1f s = %.0f t/s'%(d,d-r['held'],r['read_ms']/1e3,(d-r['held'])/r['read_ms']*1e3))
        if READ:   # A X1, B X2, B X1, A X2, ..
            seq=[(a,x) for k in range(pairs) for a,x in ([(arms[0],2*k),(arms[-1],2*k+1),(arms[-1],2*k),(arms[0],2*k+1)] if len(arms)==2 else [(a,2*k+i) for i,a in enumerate(arms)]+[(a,2*k+i) for i,a in enumerate(reversed(arms))])]
            for a,x in seq[:2*pairs*max(1,len(arms)//2)]:
                arm(a); t=other[(x*READ)%(len(other)-READ):][:READ]; r=ask(ids[:d]+t,1,1); new=d+READ-r['held']; A.append((d,a,new/r['read_ms']*1e3)); log('  way %d: %d tokens at %.0f t/s'%(a,new,A[-1][2]))
        for k in range(pairs if REPLY else 0):
            for a in (arms if k%2==0 else arms[::-1]):
                arm(a); r=ask(ids[:d],REPLY,100+k); st=r['n']-r['acc']; R.append((d,a,st,r['off']/st,r['ms']/st,r['n']/r['ms']*1e3)); log('  way %d: %d tokens, %.1f ms a step at %.2f drafts, %.1f t/s'%(a,r['n'],r['ms']/st,r['off']/st,R[-1][5]))
    p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(240)
finally:
    p.poll() is None and p.kill()
    import numpy as np
    for d in sorted({x[0] for x in R}):   # one slope for the drafts, a level for each way, weighted by steps
        v=[x for x in R if x[0]==d and x[2]>40]; X=np.array([[x[3]-2]+[float(x[1]==a) for a in arms] for x in v]); y=np.array([x[4] for x in v]); w=np.sqrt([x[2] for x in v])
        b=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]; s=y-X@b
        for i,a in enumerate(arms): u=[x[5] for x in v if x[1]==a]; log('== depth %d way %d: %.2f ms a step at 2 drafts (+- %.2f), slope %.1f; mean %.1f t/s over %d replies'%(d,a,b[1+i],s[[x[1]==a for x in v]].std()/max(1,len(u)-1)**.5,b[0],sum(u)/len(u),len(u)))
    for d in sorted({x[0] for x in A}):
        for a in arms: u=[x[2] for x in A if x[0]==d and x[1]==a]; log('== depth %d way %d: additions of %d tokens at %.0f t/s (%s)'%(d,a,READ,sum(u)/len(u),' '.join('%.0f'%z for z in u)))
