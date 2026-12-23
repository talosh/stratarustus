#!/usr/bin/env python3
"""EM7: does CPU embedding load slow the LLM's decode? (short check, real model, staging)

usage: embed_interference_test.py <strata-wm> <trunk.gguf> <ple.gguf> <embed.gguf> <out.json> [--ctx N] [--rounds N]

The engine hosts the embedding service on 127.0.0.1:18095 (CPU, the configured threads / nice). A 30K-token prompt is
read once; then GEN of it (300 tokens, greedy: decode only) alternates quiet and loaded, where loaded = a thread
posting 8 x ~430-token embedding batches back to back for the whole GEN. Reported: decode t/s per arm, the ids
(identical in every run), embedding latency while the engine decodes. Fixtures as bg_test.py ($FX).
"""
import json, os, sys, threading, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bg_test as bt  # noqa: E402

WORDS = ("the strata engine loads experts into page locked memory and streams the rest from the ssd while two quadro cards "
         "hold the hot experts and the kv cache for a long context window train jobs evict the model when they need vram").split()


def texts(seed):
    out, r = [], seed
    for _ in range(8):
        ws = []
        for _ in range(380):
            r = (r * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            ws.append(WORDS[(r >> 33) % len(WORDS)])
        out.append(" ".join(ws))
    return out


def post(port, inp):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=json.dumps({"input": inp}).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
        be = r.headers.get("x-embed-backend")
    return time.monotonic() - t, d, be


def main():
    exe, trunk, ple, emb, out = sys.argv[1:6]
    ctx = int(sys.argv[sys.argv.index("--ctx") + 1]) if "--ctx" in sys.argv else 147456
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "cpu"  # cuda: the GPU path (on demand, card 1)
    cfg = out + ".embed.toml"
    open(cfg, "w").write(f'[server]\nlisten = "127.0.0.1:18095"\n[model]\npath = "{emb}"\n[device]\nbackend = "{backend}"\n')
    big = bt.tokens(f"{bt.FX}/mix-32k.tokens")[:30000]
    env = dict(os.environ, STRATA_EMBED_CONFIG=cfg, _LOG=out + ".log")
    e = bt.Eng(exe, trunk, ple, ctx, env)
    R = {"ctx": ctx, "runs": []}
    try:
        # embedding sanity on the live service: related > unrelated, backend cpu
        _, d, be = post(18095, ["What is the capital of France?", "Paris is the capital and largest city of France.", "I like my coffee black."])
        v = [x["embedding"] for x in d["data"]]
        cos = lambda a, b: sum(x * y for x, y in zip(a, b))
        R["embed_sanity"] = {"backend": be, "rel": cos(v[0], v[1]), "unrel": cos(v[0], v[2])}
        e.gen(big, 0, "prefill=1")
        ref = None
        for rnd in range(rounds):
            for arm in ("quiet", "loaded"):
                stop, lat = threading.Event(), []

                def load():
                    k = 0
                    while not stop.is_set():
                        lat.append(post(18095, texts(1000 + k))[0])
                        k += 1
                th = None
                if arm == "loaded":
                    th = threading.Thread(target=load, daemon=True)
                    th.start()
                    time.sleep(0.5)
                g = e.gen(big, 300)
                stop.set()
                if th:
                    th.join()
                ref = ref or g["ids"]
                R["runs"].append({"round": rnd, "arm": arm, "decode_tps": g["decode_tps"], "same_ids": g["ids"] == ref,
                                  "embed_batches": len(lat), "embed_batch_s": [round(x, 3) for x in lat]})
                print(arm, rnd, round(g["decode_tps"], 2), "t/s", "same ids", g["ids"] == ref, "embed batches", len(lat),
                      "s each", [round(x, 2) for x in lat][:6], flush=True)
    finally:
        e.close()
    q = [r["decode_tps"] for r in R["runs"] if r["arm"] == "quiet"]
    l = [r["decode_tps"] for r in R["runs"] if r["arm"] == "loaded"]
    R["summary"] = {"quiet_tps": q, "loaded_tps": l, "loaded_vs_quiet": sum(l) / len(l) / (sum(q) / len(q)),
                    "all_same_ids": all(r["same_ids"] for r in R["runs"]), "embed_sanity": R["embed_sanity"]}
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["summary"]))


if __name__ == "__main__":
    main()
