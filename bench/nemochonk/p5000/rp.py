# rp.py FILE.sqlite [CARD]: where a reply's windows spend their time, by kind of kernel; stretches in which a prompt is read (turn_k) are left out
import sqlite3,sys,collections,bisect
d=sqlite3.connect(sys.argv[1]); q=d.execute
G={'main matrices':('mul8_soft_k','mul16','mv','fixed_k','relu2_k','rows_k'),'experts':('w1_soft_k','w1_k','w2_k','wsum_k','gather_k','route_k','routes_k'),'choice of positions':('iscores_k','select_wide_k','enter_k'),
   'attention':('ascore_k','avalues_k','amerge_k'),'recurrence':('gdp_k',),'exchange between cards':('xwrite_k','xadd_k','xlat_k'),'output layer':('topk_a_k','topk_b_k','topk_c_k','head_k','best_k','best_merge_k','l0_k')}
of={k:g for g,v in G.items() for k in v}
for dev in ([int(sys.argv[2])] if len(sys.argv)>2 else (0,1)):
    K=q("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where deviceId=? order by k.start",(dev,)).fetchall()
    T=[k[0] for k in K if k[2]=='turn_k']; reads=[]
    for t in T:
        if reads and t-reads[-1][1]<4e8: reads[-1][1]=t
        else: reads.append([t,t])
    lo=[a-3e7 for a,b in reads]; hi=[b+3e7 for a,b in reads]
    def inread(t): i=bisect.bisect_right(lo,t)-1; return i>=0 and t<=hi[i]
    K=[k for k in K if not inread(k[0])]
    # the pause between two replies is left out too: gaps over 30 ms
    n=sum(k[2]=='wsum_k' for k in K)/28.; ev=[]
    for s,t,k in K: ev+=[(s,1,k),(t,-1,k)]
    ev.sort(); live=collections.Counter(); share=collections.Counter(); alone=collections.Counter(); prev=ev[0][0]; whole=0
    for t,x,k in ev:
        if t-prev<3e7:
            whole+=t-prev; on=[i for i,c in live.items() if c>0]; w=[i for i in on if of.get(i)!='exchange between cards' and i not in('gather_k','route_k')]
            for i in (w or on): share[i]+=(t-prev)/len(w or on)
            if len(on)==1: alone[on[0]]+=t-prev
            if not on: share['(nothing)']+=t-prev
        prev=t; live[k]+=x
    tot=collections.Counter(); cnt=collections.Counter()
    for s,t,k in K: tot[k]+=t-s; cnt[k]+=1
    print('card %d: %.0f windows of %.2f ms'%(dev,n,whole/1e6/n)); g=collections.Counter()
    for k,v in share.items(): g[of.get(k,'(nothing)' if k=='(nothing)' else 'other')]+=v
    print('   by kind:',', '.join('%s %.2f'%(a,b/1e6/n) for a,b in g.most_common()))
    for k,v in share.most_common(24): print('  %-18s share %6.2f ms %5.1f %% | alone %6.2f, sum %6.2f ms, %6.1f a window, %7.1f us each  [%s]'%(k,v/1e6/n,100*v/whole,alone[k]/1e6/n,tot[k]/1e6/n,cnt[k]/n,tot[k]/max(1,cnt[k])/1e3,of.get(k,'-')))
