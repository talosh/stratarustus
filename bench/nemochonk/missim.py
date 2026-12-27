"""Would another choice of experts for VRAM spare short additions the missing ones (NM141)? missim.py DUMP: a record per addition: rows, experts, then f32 by expert: uses by the reply before it, by the addition, whether it was wholly in VRAM"""
import sys, numpy as np
N=14848; r=np.fromfile(sys.argv[1],np.float32).reshape(-1,2+3*N)
rows=r[:,0]; W=r[:,2:2+N]; C=r[:,2+N:2+2*N]; H=r[:,2+2*N:]>0
print(len(r),"records; whole experts in VRAM",H.sum(1)[1:].mean())
def miss(score,used,K): 
    top=np.argpartition(-score,K)[:K]; m=used.copy(); m[top]=0; return (m>0).sum(),m.sum()
def run(name,score):
    o={90:[],250:[],600:[]}; w=[]
    for i in range(5,len(r)):
        K=int(H[i].sum()); s=H[i].astype(float) if score is None else score(i)
        o[min(o,key=lambda k:abs(k-rows[i]))].append(miss(s,C[i],K))
        if i+1<len(r): w.append(miss(s,W[i+1],K)[1])
    print("%-52s"%name," ".join("%d: %4.0f missing (%5.0f uses)"%(k,*np.mean(v,0)) for k,v in o.items())," next reply's missing uses %5.0f"%np.mean(w))
# what the engine knows before addition i: W[1..i], C[0..i-1]
def dec(X,i,last,h,f=lambda x:x): return sum(f(X[j])*h**(last-j) for j in range(0,last+1))
run("as it was",None)
run("the replies' uses, decayed",lambda i:dec(W,i,i,.7))
ind=lambda x:(x>0).astype(float)
for h in (.7,.9,1.): run("used at all in earlier additions, decay %.1f"%h,lambda i:dec(C[1:],i,i-2,h,ind)+1e-4*C[0]/C[0].max())
run("uses in earlier additions",lambda i:dec(C[1:],i,i-2,.9))
run("the long text's uses",lambda i:C[0])
run("everything, uses",lambda i:C[:i].sum(0)+W[:i+1].sum(0))
def per(x,n): return 1-np.exp(-x/n)
run("likelihood from everything",lambda i:(C[:i].sum(0)+W[:i+1].sum(0))/(rows[:i].sum()+W[:i+1].sum()/400))
for a in (.25,.5,1,2): run("last reply + %.2f x earlier additions"%a,lambda i:np.minimum(W[i]+.5*W[i-1],8)/8+a*dec(C[1:],i,i-2,.9,ind)/5)
run("best possible",lambda i:C[i])
u=[(C[i]>0).sum() for i in range(5,len(r)) if rows[i]<150]; print("distinct experts an addition of 90 uses: %.0f"%np.mean(u))
