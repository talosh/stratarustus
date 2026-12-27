# one draft pass of a profile kernel by kernel, both cards: dpass.py FILE.sqlite [WHICH]
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); names=dict(c.execute("select id,value from StringIds")); w=int(sys.argv[2]) if len(sys.argv)>2 else 40
k=[(s,e,d,names[n],st) for s,e,d,n,st in c.execute("select start,end,deviceId,shortName,streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
d0=min(x[2] for x in k); em=[i for i,x in enumerate(k) if x[3]=="embed_k" and x[2]==d0]
# a pass: from its embedding to the next output layer's merge on that card
P=[]
for i in em:
    j=i
    while j<len(k) and not (k[j][3]=="best_merge_k" and k[j][2]==d0): j+=1
    if j<len(k) and k[j][1]-k[i][0]<1.2e6: P.append((i,j))
L=sorted((k[j][1]-k[i][0])/1e3 for i,j in P); print(len(P),"passes, us from embedding to merge: median %.0f, 10%% %.0f, 90%% %.0f"%(L[len(L)//2],L[len(L)//10],L[len(L)*9//10]))
i,j=P[w]; t0=k[i][0]; t1=k[j][1]
for x in k[i-14:j+4]:
    if x[1]<t0-60e3: continue
    print("%s %8.1f %6.1f  %s%s [%d]"%("card 0" if x[2]==d0 else "                              card 1",(x[0]-t0)/1e3,(x[1]-x[0])/1e3,"" ,x[3],x[4]))
