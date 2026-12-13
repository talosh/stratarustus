#!/usr/bin/env python3
"""V1 vision acceptance through the OpenAI API (upstream serve/server.py + strata-vision + `strata-wm --serve --vision`).

    python3 bench/serve/vision_test.py --url http://127.0.0.1:8090 --images DIR [--out results.json] [--key KEY]

DIR holds ocr2.png (INVOICE 9902-K, 742.60 EUR, same size as ocr.png), quadrants.png (red / green / blue / yellow, clockwise from top-left), ocr.png (INVOICE 4471-B, Total due:
318.25 EUR, Pay by 2026-12-31), zidane.jpg (two men) and webcam.jpg (a room frame from the C615: a door, a shelf or a wall in view); bench/serve/make_vision_images.py
writes the first two. Greedy, thinking off. Checks:

  quadrants   the four colours in their places (catches a swapped or broken M-RoPE h / w)
  ocr         the three lines' key strings
  photo       two people in zidane.jpg
  webcam      a non-empty description of a camera frame (1080p, ~1000 picture tokens)
  multi       two pictures in one message, asked about each (order kept)
  multiturn   turn 2 re-sends the picture; asks about it again; the engine log should show RESUME (prefix reused)
  changed     the same conversation with another picture: the answer must follow the new picture
  sameswap    the same, with a picture of the same size (ocr2.png): reuse must stop at the picture (key compare)
  text        a text-only request after the pictures
Prints one line per check and writes the answers to --out.
"""
import argparse
import base64
import json
import pathlib
import sys
import time
import urllib.request


def data_url(p: pathlib.Path) -> str:
    mime = "image/png" if p.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def chat(url, key, messages, max_tokens=300):
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"] or "", time.time() - t, out.get("usage", {})


def img(p):
    return {"type": "image_url", "image_url": {"url": data_url(p)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--images", required=True)
    ap.add_argument("--key", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = pathlib.Path(a.images)
    res, ok_all = {}, True

    def check(name, messages, want, max_tokens=300):
        nonlocal ok_all
        text, s, usage = chat(a.url, a.key, messages, max_tokens)
        low = text.lower()
        ok = all((any(w.lower() in low for w in alt) if isinstance(alt, tuple) else alt.lower() in low) for alt in want)
        ok_all &= ok
        res[name] = {"ok": ok, "seconds": round(s, 2), "usage": usage, "answer": text}
        print(f"{'PASS' if ok else 'FAIL'} {name:10s} {s:6.2f} s  prompt {usage.get('prompt_tokens')}  {text[:160]!r}", flush=True)
        return text

    q = [{"role": "user", "content": [img(d / "quadrants.png"),
                                      {"type": "text", "text": "Name the colour of each quadrant: top-left, top-right, bottom-left, bottom-right. Answer as four lines 'position: colour'."}]}]
    check("quadrants", q, ["top-left: red", "top-right: green", "bottom-left: blue", "bottom-right: yellow"])
    check("ocr", [{"role": "user", "content": [img(d / "ocr.png"), {"type": "text", "text": "Transcribe all text in the image exactly."}]}],
          ["4471-B", "318.25", "2026-12-31"])
    check("photo", [{"role": "user", "content": [img(d / "zidane.jpg"), {"type": "text", "text": "How many people are in this photo? Answer with a number word and a short description."}]}],
          [("two", "2")])
    check("webcam", [{"role": "user", "content": [img(d / "webcam.jpg"), {"type": "text", "text": "Describe this camera frame in two sentences."}]}],
          [("door", "shelf", "wall", "room", "towel")])
    check("multi", [{"role": "user", "content": [
        {"type": "text", "text": "Picture A:"}, img(d / "quadrants.png"),
        {"type": "text", "text": "Picture B:"}, img(d / "ocr.png"),
        {"type": "text", "text": "In one line each: what is picture A, and what is the total amount in picture B?"}]}],
        [("quadrant", "colour", "color", "square"), "318.25"])
    t1 = [{"role": "user", "content": [img(d / "ocr.png"), {"type": "text", "text": "What is the invoice number? Answer with the number only."}]}]
    a1 = check("turn1", t1, ["4471-B"], 40)
    t2 = t1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "And the total due? Answer with the amount only."}]
    check("multiturn", t2, ["318.25"], 40)
    # the same conversation with another picture of the same size (same pad run, same grid): only the picture's key
    # tells them apart, so the engine must not reuse the first picture's cells (ocr2.png: total 742.60)
    t3 = [{"role": "user", "content": [img(d / "ocr2.png"), t1[0]["content"][1]]},
          {"role": "assistant", "content": a1}, {"role": "user", "content": "And the total due? Answer with the amount only."}]
    check("sameswap", t3, ["742.60"], 40)
    t2b = [{"role": "user", "content": [img(d / "quadrants.png"), t1[0]["content"][1]]},
           {"role": "assistant", "content": a1}, {"role": "user", "content": "What colour is the top-left quadrant? One word."}]
    check("changed", t2b, ["red"], 40)
    check("text", [{"role": "user", "content": "What is 17 times 23? Answer with the number only."}], ["391"], 20)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("ALL PASS" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
