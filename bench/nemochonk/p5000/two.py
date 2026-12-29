# two.py N READ ROUNDS ENGINE..: reads the same fresh pieces with each engine, engines in turn, one load each (cards hold one engine at a time)
import subprocess,sys,re,os,collections
S=os.path.dirname(os.path.abspath(__file__))+'/'; depth,read,rounds=sys.argv[1:4]; E=sys.argv[4:]; R=collections.defaultdict(list)
for r in range(int(rounds)):
    for e in (E if r%2==0 else E[::-1]):
        o=subprocess.run([S+'as_service.sh','python3',S+'trial.py',S+e,'D',depth,'0','2'],capture_output=True,text=True,env=dict(os.environ,READ=read,REPLY='0')).stdout
        v=[float(x) for x in re.findall(r'tokens at (\d+) t/s\n',o)]; first=re.findall(r'new in \S+ s = (\d+) t/s',o); R[e]+=v; print(r,e,'first',first,'additions',v or o[-300:],flush=True)
for e in E: print('== %s: %.0f t/s over %d reads (%s)'%(e,sum(R[e])/max(1,len(R[e])),len(R[e]),' '.join('%.0f'%x for x in R[e])))
