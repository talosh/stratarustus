#!/usr/bin/env python3
"""Speed and needle probe for interleaved model A/B: variant_speed.py <url> <out.jsonl> <round>. Greedy, thinking off, same prompts for
every model. Logs other GPU processes and clocks with each sample (the cards are shared). Stdlib only."""
import json, subprocess, sys, time, urllib.request
u, out, rnd = sys.argv[1:4]
def chat(t, n):
    b = {"model": "x", "messages": [{"role": "user", "content": t}], "temperature": 0, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(u + "/v1/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=900).read()); return d["choices"][0]["message"]["content"] or "", d.get("timings") or {}, d["usage"]
smi = lambda q: subprocess.run(["nvidia-smi", q, "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")[:-1]
m = json.load(urllib.request.urlopen(u + "/v1/models"))["data"][0]["id"]
def log(k, s, tm, us, **x):
    r = dict(model=m, round=rnd, case=k, prompt=us.get("prompt_tokens"), prefill_tps=tm.get("prompt_per_second"), decode_tps=tm.get("predicted_per_second"),
             n=us.get("completion_tokens"), draft_n=tm.get("draft_n"), draft_acc=tm.get("draft_n_accepted"), gpu=smi("--query-gpu=clocks.sm,temperature.gpu,clocks_throttle_reasons.active"),
             other=[p for p in smi("--query-compute-apps=process_name,used_memory") if "strata" not in p], **x)
    open(out, "a").write(json.dumps(r) + "\n"); print({k: v for k, v in r.items() if k not in ("text",)}, flush=True)
for i, (lo, n) in enumerate(((0, 1600), (90000, 1600), (200000, 5700))):
    w = [f"Log entry {j}: pump {j * 7 % 91} reported pressure {j * 13 % 997}." for j in range(lo, lo + n)]
    code = str(48213 + 1111 * i); w.insert(n // 3, f"Note: the access code of the archive room is {code}.")
    s, tm, us = chat(f"Document {i}.\n" + "\n".join(w) + "\n\nWhat is the access code of the archive room? Digits only.", 200)
    log("prefill+needle", s, tm, us, needle_ok=code in s, text=s[:400])
for p in ("Explain how a CPU cache hierarchy works: lines, associativity, write-back and false sharing. Clear paragraphs.",
          "Write a Python LRU cache class with get, put and resize, type hints, docstrings and pytest tests."):
    s, tm, us = chat(p, 600); log("decode", s, tm, us)
