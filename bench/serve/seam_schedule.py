#!/usr/bin/env python3
"""UR5K-30: real requests replayed through a model of the engine and of the compaction schedule, to compare schedules without the cards.

The trace (seam_schedule_trace.json) holds 482 requests of one agent, 2026-12-26 13:56 to 15:40: [tokens the conversation grew by, tokens of the reply, seconds
until the next request, tokens read]. The model: the foreground decodes 130 t/s, the background has its share of that time and all of the pauses; a job reads its
prompt, writes, reads the new conversation, catches up twice. Each figure is the mean of 60 runs that begin at different requests. It is a model: with the schedule
in service it gives 7.6 compactions an hour, 323 s each, 46 % switched early; the log had 7.2, 325 s and 5 of 13.

seam_schedule_trace2.json: 498 requests of the same agent, 15:56 to 18:08, which the model was not made from. There it is too dark for the schedule in service
(68 to 72 % early; the log: 6 of 17). One update refused is in it, not two in a row (#32).

  seam_schedule.py [--trace file] [--short]
"""
import argparse, json, os, random, statistics as st

WROTE=[2976,1670,2370,2702,4615,4508,2337,2807,5394,6144,3115,1571]
# all 32 updates to 18:08: 5 of them refused (one twice); GOOD: the same without the thinking aloud of #18 and #21, which the check stops
ALL32=[2976,1670,2370,2702,4615,4508,2337,2807,5394,6144,3115,6144,1571,1834,3772,3165,2535,5723,2599,2068,6026,2976,3751,6144,4124,5289,2650,4859,2627,2863,6144]
GOOD=[{5723:1490,6026:1047}.get(x,x) for x in ALL32]
CAUGHT=8/38         # attempts that went astray: 6 refused, #18 and #21 thought aloud first
class Plan:
    """the schedule in service on 2026-12-26 13:50 to 15:40 (UR5K-23, 25)"""
    start=118784; urgent=167936; hold=178913; lo=.25; hi=.6; at=.7; finish=False; live=False; pf=960.; records=45000; question=9000; wrote=None; astray=1/13; caught=0.; writes=WROTE; count_coming=False; est_pf=900.; est_gen=80.; gen=85.; slow=.80; idle=8.
def sim(T,p,seed=0):
    rnd=random.Random(seed); n=95000; now=0.; job=None; waits=[]; ends=[]; early=0; grow_rate=80.; res = dict(jobs=0); last_end = -1e9
    k=rnd.randrange(len(T)); L=T[k:]+T[:k]
    def share():
        if job is None: return 0
        t=now-job['t0']; growth=(n-job['n0'])/t if t>60 and n>job['n0'] else grow_rate; growth=max(growth,1)
        rest_w=max(0,(4096 if job['w0'] else 0)-job['written']) if job['state']=='mem' else 0
        coming=(12288+12288+n-job['n0']) if job['state']=='mem' else (n-job['read_to'] if p.count_coming else 0)
        need=((job['read'] if job['state'] in('mem','reb') else 0)+coming)/p.est_pf+rest_w/p.est_gen
        left=max(10,(job['n0']+p.at*(p.urgent-job['n0'])-n)/growth); return min(p.hi,max(p.lo,round(need/left*20)/20))
    def work(sec):
        """the background has the engine for so many seconds"""
        nonlocal job,now
        while job and sec>0:
            if job['read']>0:
                d=min(sec,job['read']/p.pf); job['read']-=d*p.pf; sec-=d
                if job['read']>1: return
                job['read']=0
            if job['state']=='mem':
                if job['written']<job['write']:
                    d=min(sec,(job['write']-job['written'])/p.gen); job['written']+=d*p.gen; sec-=d
                    if job['written']<job['write']-.5: return
                if job['refused']:
                    job.update(refused=False,read=p.question if p.live else p.records,written=0,write=rnd.choice(p.writes)); continue
                if job['strays']:         # stopped after 100 tokens: its prompt is read again
                    job.update(strays=job['strays']-1,read=p.question if p.live else p.records,written=0,write=100 if job['strays']>1 else job['whole']); continue
                job['state']='reb'; job['mem_t']=now-job['t0']; job['read']=job['base']+n-job['n0']; job['read_to']=n; job['catch']=0
            elif job['state']=='reb':
                rest=n-job['read_to']
                if job['catch']<2 and rest>1024: job['catch']+=1; job['read']=rest; job['read_to']=n
                else: finish(rest); return
    def finish(rest,early_=False):
        nonlocal job,n,last_end,early
        res['jobs']+=1; ends.append(now-job['t0']); early+=early_
        job=dict(done=True,rest=rest,size=16424+job['base']+n-job['n0'],n1=n); pend.append(job); job=None; last_end=now
    pend=[]
    for x in L:
        # the request: its prompt is what was there plus the growth
        n+=x['grow']; extra=0
        if pend:
            q=pend.pop(); extra=q['rest']+0.; n=int(q['size']+n-q['n1'])
        if job and job['state']!='mem':
            limit=max(p.hold,p.urgent) if p.finish else p.urgent
            if n>=limit:
                rest=job['read']+n-job['read_to']
                if n>=p.hold: extra+=rest; finish(0,True); q=pend.pop(); n=int(q['size']+n-q['n1'])
                else: finish(rest,True)
        elif job and n>=p.hold:
            # waits for the memory, then reads the rest itself
            w=0
            while job and job['state']=='mem' and w<600: w+=1; now+=1; work(1)
            extra+=w*1300
            if job: extra+=job['read']+n-job['read_to']; finish(0,True)
            if pend: q=pend.pop(); n=int(q['size']+n-q['n1'])
        rd=.15+x['new']/1200; w=rd+extra/1350; now+=w
        if extra>1024: waits.append(extra/1350)
        if job is None and not pend and n>=p.start and now-last_end>0:
            wr=p.wrote or rnd.choice(p.writes); strays=0
            while strays<2 and rnd.random()<p.caught: strays+=1
            keep=12288+rnd.random()*9000
            job=dict(t0=now,n0=n,state='mem',read=p.question if p.live else p.records*rnd.uniform(.8,1.25),written=0,write=100 if strays else wr,whole=wr,strays=strays,w0=1,refused=rnd.random()<p.astray,base=7500+keep,wait=p.idle)
        # the reply
        left=x['out']
        while left>1e-6:
            s=share() if job else 0
            if job and job['wait']>0: job['wait']-=1; s=0
            v=130*(1-s)*(p.slow if s else 1); d=min(1.,left/v); left-=v*d; now+=d
            if job and s: work(d*s)
        now+=x['gap']
        if job: work(x['gap'])
    res.update(time=now,waits=waits,early=early,dur=ends); return res


def show(name, p, T, runs=60):
    r = [sim(T, p, i) for i in range(runs)]
    w = sorted(y for x in r for y in x["waits"]); jobs = sum(x["jobs"] for x in r); hours = sum(x["time"] for x in r) / 3600
    print("%-46s %5.2f s a step | %4.1f compactions/h, %3.0f s, early %4.1f %% | waits > 5 s: %3.1f/h, > 15 s: %3.1f/h, all %3.0f s/h" % (
        name, sum(x["time"] for x in r) / runs / len(T), jobs / hours, st.mean(d for x in r for d in x["dur"]), 100 * sum(x["early"] for x in r) / max(jobs, 1),
        sum(y > 5 for y in w) / hours, sum(y > 15 for y in w) / hours, sum(w) / hours), flush=True)


def plan(**k):
    return type("Q", (Plan,), k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=os.path.dirname(os.path.abspath(__file__)) + "/seam_schedule_trace.json")
    ap.add_argument("--short", action="store_true", help="only the plans with the failures of the 32 compactions")
    T = [dict(zip(("grow", "out", "gap", "new"), x)) for x in json.load(open(ap.parse_args().trace))]
    show("in service", Plan, T)
    finish = dict(finish=True, count_coming=True)
    show("+ FINISH, what comes is counted (UR5K-29)", plan(**finish), T)
    now = dict(astray=5 / 32, writes=ALL32)
    show("in service, failures as in the 32 to 18:08", plan(**now), T)
    fixes = dict(finish, astray=.0, caught=CAUGHT, writes=GOOD, lo=.45, hi=.75)
    show("fixes only (28, 29): strays stopped, read again", plan(**fixes), T)
    show("    the same, twice as many strays", plan(**dict(fixes, caught=2 * CAUGHT)), T)
    show("    the same, the check sees none of them", plan(**dict(fixes, caught=0., astray=5 / 32, writes=ALL32)), T)
    show("+ pieces of 2,048 (27), asked live (26)", plan(**dict(fixes, live=True, pf=1250., est_pf=1200.)), T)
    if ap.parse_args().short:
        raise SystemExit
    sure = dict(finish, astray=.03, wrote=2800)
    fast = dict(sure, pf=1250., est_pf=1200.)
    show("+ none goes astray (28), share 0.45-0.75", plan(**sure, lo=.45, hi=.75), T)
    show("+ pieces of 2,048 (27)", plan(**fast, lo=.45, hi=.75), T)
    for lo, hi in ((.25, .6), (.35, .6), (.45, .6), (.45, .75), (.5, .75)):
        show("+ asked in the conversation (26), %.2f-%.2f" % (lo, hi), plan(**fast, live=True, lo=lo, hi=hi), T)
    for start in (102400, 110592, 126976, 135168):
        show("    the same, 0.45-0.75, from %d on" % start, plan(**fast, live=True, lo=.45, hi=.75, start=start), T)
