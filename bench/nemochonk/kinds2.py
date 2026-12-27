# kernel times by kind: kinds2.py FILE.sqlite [N]
import sqlite3,collections,sys,numpy as np
c=sqlite3.connect(sys.argv[1]); N=dict(c.execute("select id,value from StringIds")); t=collections.defaultdict(list)
for s,e,n in c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL"): t[N[n]].append((e-s)/1e3)
for k in sorted(t,key=lambda k:-sum(t[k]))[:int(sys.argv[2]) if len(sys.argv)>2 else 45]:
    v=np.array(t[k]); print("%-22s n %7d  sum %8.1f ms  mean %7.1f us  median %6.1f  95%% %7.1f"%(k,len(v),v.sum()/1e3,v.mean(),np.median(v),np.percentile(v,95)))
