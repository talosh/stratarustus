# reply windows of a profile: time by kernel a window and card, and the mean timeline of the attention blocks' main stream: deepwin.py FILE [CARD]
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); q=c.execute; S=dict(q("select id,value from StringIds")); dev=int(sys.argv[2]) if len(sys.argv)>2 else 0
k=[(a,b,S[n],st,x,y) for a,b,n,st,x,y in q("select start,end,shortName,streamId,gridX,gridY from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,))]
# a window of the model: from an embed_k with 3 copies to best_merge_k behind it; take those between which there is no chunk kernel
em=[i for i,x in enumerate(k) if x[2]=="embed_k"]
bm=[i for i,x in enumerate(k) if x[2]=="best_merge_k"]
wins=[]
for i in em:
    j=next((j for j in bm if j>i),None)
    if j is None: continue
    n=sum(1 for x in k[i:j] if x[2]=="gdp_k")
    if n==32: wins.append((i,j))
print(len(wins),"windows")
dur=collections.Counter(); cnt=collections.Counter(); tot=0
for i,j in wins:
    tot+=k[j][1]-k[i][0]
    for x in k[i:j+1]: dur[x[2]]+=x[1]-x[0]; cnt[x[2]]+=1
n=len(wins); print("model window %.2f ms"%(tot/n/1e6))
for nm,v in dur.most_common(24): print("  %-14s %6.0f us  %5.1f x %6.1f"%(nm,v/n/1e3,cnt[nm]/n,v/cnt[nm]/1e3))
# spans between the block ends (mulx_k) by kind of block
sp=collections.defaultdict(list); line=collections.defaultdict(list)
for i,j in wins:
    ends=[t for t in range(i,j+1) if k[t][2]=="mulx_k"]
    last=k[i][1]; prev=i
    for e in ends:
        seg=k[prev:e+1]; kind="attn" if any(x[2]=="select3_k" for x in seg) else "gdp" if any(x[2]=="gdp_k" for x in seg) else "ffn"
        sp[kind].append(k[e][1]-last)
        if kind=="attn":
            m=k[e][3]
            line[tuple(x[2] for x in seg if x[3]==m)].append([(x[0]-last,x[1]-last) for x in seg if x[3]==m])
        last=k[e][1]; prev=e+1
for a,v in sp.items(): print("%-5s %.1f us x %.1f a window"%(a,sum(v)/len(v)/1e3,len(v)/n))
names,v=max(line.items(),key=lambda t:len(t[1])); print(len(v),"attention blocks, mean start and end behind the last block's end")
for i,nm in enumerate(names): print("  %-14s %6.1f %6.1f   %5.1f"%(nm,sum(x[i][0] for x in v)/len(v)/1e3,sum(x[i][1] for x in v)/len(v)/1e3,sum(x[i][1]-x[i][0] for x in v)/len(v)/1e3))
