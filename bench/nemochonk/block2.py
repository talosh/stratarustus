# MoE blocks of reply windows on one card: one listed kernel by kernel, then the median length of the parts over many
import sqlite3,sys,statistics as st
d=sqlite3.connect(sys.argv[1]); q=d.execute; names={i:s for i,s in q("select id,value from StringIds")}
K=[(s/1e3,e/1e3,r,names[n],gx*gy) for s,e,r,n,gx,gy in q("select start,end,streamId,shortName,gridX,gridY from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=0 order by start")]
X=[i for i,k in enumerate(K) if k[3]=="xwrite_k" and k[4]==9]
B=[(a,c) for a,b,c in zip(X,X[1:],X[2:]) if any(k[3]=="route_k" for k in K[a:b]) and any(k[3]=="gdp_k" for k in K[a:b]) and K[c][1]-K[a][1]<700]
print(len(B),"MoE blocks of three rows, median %.0f us, p10 %.0f"%(st.median(K[c][1]-K[a][1] for a,c in B),sorted(K[c][1]-K[a][1] for a,c in B)[len(B)//10]))
L=sorted(B,key=lambda x:K[x[1]][1]-K[x[0]][1]); a,c=L[len(L)//2]; t0=K[a][1]
for k in K[a:c+1]: print("%7.1f %7.1f  %5.1f us  stream %3d  %-12s %d"%(k[0]-t0,k[1]-t0,k[1]-k[0],k[2],k[3],k[4]))
