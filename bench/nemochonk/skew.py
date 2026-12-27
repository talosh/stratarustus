# skew.py FILE: the exchanges of fused products seen from both cards: one-way latency (own values complete on one card -> all there on the other) and how far the cards are out of step
import sys,numpy as np
sys.path.insert(0,"/nvme/strata-nemochonk/scratch"); from fullview import load
f=sys.argv[1]; G=[]
for c in (0,1):
    t0,t1,k,sm=load(f+".%d"%c)
    a=np.sort(t0[k==60]); cut=np.flatnonzero(np.diff(a)>12)+1; g=[(x.min(),x.max()) for x in np.split(a,cut)]
    b=np.sort(t0[k==61]); kinds=np.where(k==43)[0]
    R=[]
    for lo,hi in g:
        j=np.searchsorted(b,lo); m=b[j:j+16]; m=m[m<hi+400]
        # as many as rows
        n=((a>=lo)&(a<=hi)).sum(); m=m[:n]
        if len(m)==n: R.append((hi,m.max(),n))
    G.append(R)
print("exchanges",[len(g) for g in G])
# match by order: rows must agree; find the shift that agrees best
A,B=G; best=max(range(-6,7),key=lambda s:sum(A[i][2]==B[i+s][2] for i in range(max(0,-s),min(len(A),len(B)-s))))
P=[(A[i],B[i+best]) for i in range(max(0,-best),min(len(A),len(B)-best))]
a0=np.array([p[0][0] for p in P]); b0=np.array([p[0][1] for p in P]); a1=np.array([p[1][0] for p in P]); b1=np.array([p[1][1] for p in P]); n=np.array([p[0][2] for p in P])
print("shift",best,"rows agree %.3f"%np.mean([p[0][2]==p[1][2] for p in P]))
L=((b0-a1)+(b1-a0))/2
ok=np.abs(L-np.median(L))<60
off=(a0-a1)  # clock offset + skew
w=201; o=np.array([np.median(((b0-a1)-(b1-a0))[max(0,i-w//2):i+w//2+1]/2) for i in range(len(L))])
# b0-a1 = off+L0 ; b1-a0 = -off+L1 -> off = ((b0-a1)-(b1-a0))/2 if L0=L1
skew=a0-a1-o; q=lambda v:"p10 %.1f p25 %.1f p50 %.1f p75 %.1f p90 %.1f mean %.1f"%(*np.percentile(v,[10,25,50,75,90]),np.mean(v))
print("one-way latency (mean of both ways):",q(L[ok])); print("|skew| of own values complete:",q(np.abs(skew[ok])))
near=ok&(np.abs(skew)<2); print("latency when within 2 us of each other (%d):"%near.sum(),q(L[near]))
for r in (1,2,3): 
    z=near&(n==r)
    if z.sum()>20: print("  %d rows:"%r,q(L[z]))
print("card 0 waits after its own:",q((b0-a0)[ok]),"\ncard 1:",q((b1-a1)[ok]))
