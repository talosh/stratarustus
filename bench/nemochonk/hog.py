# hog.py KIND N SECONDS: c = compute in the cache, m = work through 64 MB each, r = read 32 MB each
import multiprocessing as m,sys,time
import numpy as np
def f(k,s):
    n=2000 if k=="c" else 4_000_000
    a=np.ones(n); b=a.copy(); e=time.time()+s
    while time.time()<e:
        for _ in range(2000 if k=="c" else 1):
            if k=="r": a.sum()
            else: np.add(a,b,out=b)
if __name__=="__main__":
    p=[m.Process(target=f,args=(sys.argv[1],float(sys.argv[3]))) for _ in range(int(sys.argv[2]))]; [x.start() for x in p]; [x.join() for x in p]
