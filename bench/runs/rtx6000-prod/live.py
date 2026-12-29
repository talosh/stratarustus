import json, time, urllib.request, random
U="http://127.0.0.1:8080/v1"
def post(p,b,u=U):
    return urllib.request.urlopen(urllib.request.Request(u+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=400)
def chat(name,msgs,n=400,**k):
    t=time.time(); first=None; txt=""; think=""; calls=[]; use=None; fin=None
    for l in post("/chat/completions",dict(model="qwen4-q6-144k",messages=msgs,max_tokens=n,stream=True,stream_options={"include_usage":True},**k)):
        if not l.startswith(b"data: {"): continue
        d=json.loads(l[6:]); use=d.get("usage") or use
        for c in d.get("choices",[]):
            x=c["delta"]; fin=c.get("finish_reason") or fin
            if x.get("content") or x.get("reasoning_content") or x.get("tool_calls"): first=first or time.time()
            txt+=x.get("content") or ""; think+=x.get("reasoning_content") or ""; calls+=x.get("tool_calls") or []
    e=time.time(); o=use["completion_tokens"]
    print("%-28s prompt %6d (cached %s), first token %6.2f s, %d tokens at %.0f t/s, %s | %s"%(name,use["prompt_tokens"],(use.get("prompt_tokens_details") or {}).get("cached_tokens"),first-t,o,o/max(e-first,1e-3),fin,(txt or think or json.dumps(calls))[:110].replace("\n"," ")),flush=True)
    return txt
print(json.load(urllib.request.urlopen(U+"/models"))["data"][0]["id"])
chat("effort max",[{"role":"user","content":"What is 17*23? Answer with the number."}],600,reasoning_effort="max")
chat("effort off",[{"role":"user","content":"Name three rivers of Europe."}],100,reasoning_effort="none")
chat("code",[{"role":"user","content":"Write a Rust LRU cache with tests."}],1200,reasoning_effort="low")
T=[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
chat("tool call",[{"role":"user","content":"Show me what /etc/hostname contains."}],400,tools=T)
e=json.load(post("/embeddings",{"model":"bge-small-en-v1.5","input":"hello"},"http://127.0.0.1:8095/v1")); print("embedding of",len(e["data"][0]["embedding"]))
R=random.Random(3); W=open("/nvme/stratarustus-nemo/EXPERIMENTS.md").read().split()
def text(n): return " ".join(W[(i:=R.randrange(len(W)-400)):i+400][j] for _ in range(n) for j in range(400))
W1=[]
def doc(blocks):
    o=[]
    for b in range(blocks): i=R.randrange(len(W)-400); o+=W[i:i+400]
    return " ".join(o)
for target in (60,85):
    a=doc(target); m=[{"role":"user","content":"The secret word is KESTREL-%d.\n%s\n\nWhat is the secret word given at the very start?"%(target,a)}]
    r=chat("long, new",m,300,reasoning_effort="low"); m+=[{"role":"assistant","content":r},{"role":"user","content":"Say it again, spelled backwards."}]
    chat("long, next turn",m,300,reasoning_effort="low")
chat("short after it",[{"role":"user","content":"Hello!"}],60,reasoning_effort="low")
