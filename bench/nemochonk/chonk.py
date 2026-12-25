#!/usr/bin/env python3
"""Run one upstream NemoChonk engine configuration over a fixed greedy workload (the --serve line protocol, same token ids for every arm).

    chonk.py ARM [--card-mib 16384] [--ctx 32768] [--gen 128] [--pp 4096,16384] [--out DIR] [-- extra engine args]

ARM: ultra (.strata pack, ncx, both cards) | q8-peer (UD-Q8_K_XL GGUF, card 0 lead + card 1 expert tier) | q8-pipe (same file, block split)
--card-mib N starts vram_stub.py first, so each card has only N MiB. The RTX 6000s are CUDA 0 and 1 here (PCI ids 1 and 2).
Refuses to start while another compute process holds the two cards.
"""
import argparse, json, os, signal, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path("/nvme/strata-nemochonk"); M = ROOT / "models"; Q8 = M / "unsloth-q8kxl"
P = "NemoChonk-Nano-95B-A7B"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src/terminal/tools"), str(ROOT / "src/terminal")]
ARMS = {
    "ultra": [ROOT / "build/ncx", "--serve", "--model", M / f"{P}-Ultra.strata", "--peer-device", "1", "--peer-pool"],
    "q8-peer": [ROOT / "build/strata-nemochonk", "--serve", "--model", Q8 / f"{P}-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                "--gpus", "1", "--gpu-ids", "0", "--peer-device", "1", "--peer-direct", "1"],
    "q8-pipe": [ROOT / "build/strata-nemochonk", "--serve", "--model", Q8 / f"{P}-Preview-UD-Q8_K_XL-00001-of-00002.gguf", "--gpus", "2"],
}
PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with get and put in O(1), then explain the invariants it keeps.",
    "json": "Return a JSON array of 12 fictional employees with id, name, role, city and salary fields. Only output the JSON.",
    "prose": "Describe how a mechanical watch keeps time, for a curious reader, in a few paragraphs.",
    "reason": "A train leaves at 14:10 at 80 km/h; another leaves the same station at 14:40 at 110 km/h on the same track. When and where does it catch up?",
}
ap = argparse.ArgumentParser()
ap.add_argument("arm", choices=ARMS); ap.add_argument("--card-mib", type=int); ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--more", action="store_true", help="four more prompts (for routing traces)"); ap.add_argument("--gen", type=int, default=128); ap.add_argument("--pp", default="4096,16384"); ap.add_argument("--label")
ap.add_argument("--out", type=Path, default=ROOT / "runs"); ap.add_argument("--ready-s", type=int, default=900)
argv = sys.argv[1:]; extra = []
if "--" in argv: k = argv.index("--"); argv, extra = argv[:k], argv[k + 1:]
a = ap.parse_args(argv)
if a.more: PROMPTS |= {
    "rust": "Write a Rust function that merges overlapping intervals, with unit tests, and explain its complexity.",
    "ukr": "Поясни українською, чому небо блакитне, а захід сонця червоний.",
    "tool": "Given a Linux server that slowly runs out of file descriptors, list the commands you would run, in order, and what each result would tell you.",
    "math": "Prove that there are infinitely many primes congruent to 3 modulo 4.",
}
label = a.label or a.arm + (f"-{a.card_mib}" if a.card_mib else "")
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1,2",
           LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""))

def smi():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): int(l.split(",")[1]) for l in q.splitlines()}
busy = {k: v for k, v in smi().items() if k in (1, 2) and v > 300}
if busy: sys.exit(f"cards in use (MiB): {busy}")

import nemochonk_tokenizer as NT
tdir = M / "tokenizer-serve"
if not (tdir / "vocab.json").exists(): NT.convert_tekken(M / "tokenizer/tekken.json", tdir)
codec = NT.ChatCodec.from_dir(tdir)
def chat(t, effort="low"): return codec.encode(codec.render([{"role": "user", "content": t}], reasoning_effort=effort))
corpus = codec.encode("\n".join(p.read_text() for p in sorted((HERE / "../../docs").resolve().glob("*.md"))), False)

a.out.mkdir(parents=True, exist_ok=True)
log = open(a.out / f"{label}.engine.log", "w")
stub = None
eng = None
def cleanup(*_):
    for p in (eng, stub):
        if p and p.poll() is None:
            p.terminate()
            try: p.wait(30)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
res = {"label": label, "arm": a.arm, "ctx": a.ctx, "card_mib": a.card_mib, "gen": {}, "prefill": {}}
try:
    if a.card_mib:
        stub = subprocess.Popen([sys.executable, str(HERE / "vram_stub.py"), "--card-mib", str(a.card_mib)], env=env, stdout=subprocess.PIPE, text=True)
        for l in stub.stdout:
            print("stub:", l.strip())
            if l.startswith("READY"): break
        else: sys.exit("stub failed")
        res["stub_used_mib"] = smi()
    cmd = [str(x) for x in ARMS[a.arm]] + ["--ctx", str(a.ctx)] + extra
    res["cmd"] = cmd; print(" ".join(cmd), flush=True)
    t0 = time.time()
    eng = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    dog = threading.Timer(a.ready_s, eng.kill); dog.start()
    for l in eng.stdout:
        if l.startswith("INFO"): res["info"] = l.strip()
        if l.startswith("READY"): break
    else: sys.exit(f"engine ended before READY, rc={eng.wait()}: see {log.name}")
    dog.cancel(); res["load_s"] = round(time.time() - t0, 1); res["vram_ready_mib"] = smi()
    print(f"READY {res['load_s']} s, VRAM {res['vram_ready_mib']}", flush=True)

    def gen(ids, n):
        dog = threading.Timer(300, eng.kill); dog.start(); t = time.time(); first = None; toks = []
        eng.stdin.write(f"GEN {n} temperature=0 seed=1 {','.join(map(str, ids))}\n"); eng.stdin.flush()
        for l in eng.stdout:
            f = l.split()
            if not f: continue
            if f[0] == "T": first = first or time.time(); toks += [int(x) for x in f[1:]]
            elif f[0] == "ERR": dog.cancel(); return {"error": l.strip()}
            elif f[0] == "DONE":
                dog.cancel(); end = time.time()
                r = {"n": len(toks), "ttft_s": round((first or end) - t, 3), "decode_tps": round((len(toks) - 1) / max(1e-6, end - (first or end)), 2) if len(toks) > 1 else None,
                     "prompt": len(ids), "engine_prompt_ms": float(f[3]), "done": l.strip(), "ids": toks}
                if len(f) > 10 and int(f[10]): r["expert_hit"] = round(int(f[9]) / int(f[10]), 4)
                return r
        return {"error": f"engine ended rc={eng.wait()}"}
    gen(chat("Say hello."), 32)                                          # warm-up, not recorded
    for name, text in PROMPTS.items():
        r = gen(chat(text), a.gen); res["gen"][name] = r
        if "error" in r: print(name, r); break
        r["text"] = codec.decode(r["ids"]); print(f"{name:7s} {r['decode_tps']} t/s  ttft {r['ttft_s']} s  hit {r.get('expert_hit')}", flush=True)
    for k, n in enumerate(int(x) for x in a.pp.split(",") if x):
        if n + 64 > a.ctx or len(corpus) < n + 100 * k: continue
        r = gen([1, 1000 + k] + corpus[100 * k: 100 * k + n - 2], 32); res["prefill"][n] = r     # own first tokens: no prefix reuse
        if "error" in r: print("prefill", n, r); break
        r["tps"] = round(n / r["ttft_s"], 1); print(f"prefill {n}: {r['tps']} t/s, then {r['decode_tps']} t/s", flush=True)
    res["vram_end_mib"] = smi()
    try: res["rss_gib"] = round(int(next(l for l in open(f"/proc/{eng.pid}/status") if l.startswith("VmRSS")).split()[1]) / 2**20, 1)
    except (OSError, StopIteration): pass
    v = [r["decode_tps"] for r in res["gen"].values() if r.get("decode_tps")]
    if v: res["decode_mean_tps"] = round(sum(v) / len(v), 2)
    print("mean decode", res.get("decode_mean_tps"), "| VRAM", res["vram_end_mib"], "| RSS GiB", res.get("rss_gib"))
finally:
    cleanup(); log.close()
    (a.out / f"{label}.json").write_text(json.dumps(res, indent=1, default=str))
