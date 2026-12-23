"""rc2-144k config smoke: a thinking and a non-thinking request that send no sampling (as chatus), then the engine's view.

    python bench/serve/sc144_smoke.py --url http://127.0.0.1:8097 --log <engine.log>

Expects: the thinking request sampled at temperature 0.98 / top_p 0.95 / top_k 20 (patch 0003 `sampling_thinking`), the
non-thinking one at the card's 0.7 / 0.8 / 20, and the lenient diagnostic line (WM_SPEC_LENIENT) on sampled replies.
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path


def ask(url, think, text):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"], d.get("usage", {}), time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8097")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    out = {}
    for name, think, text in (("thinking", True, "What is 17 * 23? Answer with the number."),
                              ("non_thinking", False, "Name three prime numbers.")):
        pos = Path(a.log).stat().st_size
        msg, usage, wall = ask(a.url, think, text)
        time.sleep(0.5)
        with open(a.log, errors="replace") as f:
            f.seek(pos)
            lines = f.read().splitlines()
        gen = [l for l in lines if "GEN prompt" in l]
        spec = [l for l in lines if l.startswith("[spec]")]
        m = re.search(r"(greedy|T=\S+ top_k=\S+ top_p=\S+ min_p=\S+)", gen[-1]) if gen else None
        out[name] = {"sampling": m.group(1) if m else None, "lenient_line": spec[-1] if spec else None,
                     "content": (msg.get("content") or "")[:120], "completion_tokens": usage.get("completion_tokens"), "wall_s": round(wall, 2)}
        print(name, json.dumps(out[name]))
    ok = (out["thinking"]["sampling"] or "").startswith("T=0.98 top_k=20 top_p=0.95") and \
         (out["non_thinking"]["sampling"] or "").startswith("T=0.7 top_k=20 top_p=0.8")
    print("SMOKE", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
