import json,time,urllib.request,random
R=random.Random(9); W=open("/nvme/stratarustus-nemo/EXPERIMENTS.md").read().split()
def doc(b): return " ".join(w for _ in range(b) for i in [R.randrange(len(W)-400)] for w in W[i:i+400])
m=[{"role":"system","content":"You are a careful engineering assistant."},{"role":"user","content":"The project's code name is KESTREL-77 and the deadline is 14 March. Keep that in mind. Notes:\n"+doc(20)}]
t0=time.time()
for turn in range(34):
    t=time.time(); f=None; txt=th=""; u={}
    b=dict(model="qwen4-q6-144k",messages=m,max_tokens=300,stream=True,stream_options={"include_usage":True},strata_seamless=True,user="prodtest",reasoning_effort="low")
    for l in urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json","x-strata-seamless":"1"}),timeout=300):
        if not l.startswith(b"data: {"): continue
        d=json.loads(l[6:]); u=d.get("usage") or u
        for c in d.get("choices",[]):
            x=c["delta"]; a,b2=x.get("content") or "",x.get("reasoning_content") or ""
            if a or b2: f=f or time.time()
            txt+=a; th+=b2
    e=time.time(); f=f or e; n=u.get("completion_tokens",0)
    print("%2d at %4.0f s: prompt %6d cached %s, first %5.2f s, %3d tokens %4.0f t/s | %s"%(turn,e-t0,u.get("prompt_tokens",0),(u.get("prompt_tokens_details") or {}).get("cached_tokens"),f-t,n,n/max(e-f,1e-3),txt[:70].replace("\n"," ")),flush=True)
    m.append({"role":"assistant","content":txt or "ok"})
    if turn>0 and u.get("prompt_tokens",0)<last-20000 and not globals().get("asked"): asked=turn
    last=u.get("prompt_tokens",0)
    if globals().get("asked"):
        if turn>=asked+2: break
        m.append({"role":"user","content":"What is the project's code name and the deadline? One line."}); continue
    if time.time()-t0>330: break
    m.append({"role":"user","content":"More notes, summarise them in two sentences:\n"+doc(7)})
