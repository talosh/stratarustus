#!/usr/bin/env python3
"""Pictures across several conversations and across compaction, through the server's API.

    vision_sessions_test.py --url URL --images DIR [--part sessions|compaction] [--log ENGINE_LOG]

DIR: quadrants.png, ocr.png (INVOICE 4471-B, 318.25 EUR) and ocr2.png (same size, 742.60 EUR), as make_vision_images.py and vision_test.py have them.
sessions: two conversations with pictures and one of text take turns; each must be answered from its own picture, and a swapped picture must not be
served from a kept conversation. compaction: a long conversation (server started with seamless compaction opted in, small context) with facts early and a picture after them;
right after the first compaction has been taken over (the picture still among the messages kept), the picture and the facts must be known. A picture that a later
compaction summarises is written as [picture]: only what was said about it stays.
"""
import argparse, base64, json, pathlib, re, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--part", default="sessions")
ap.add_argument("--turns", type=int, default=40)
a = ap.parse_args()
D = pathlib.Path(a.images)
bad = 0


def img(name):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode((D / name).read_bytes()).decode()}}


def ask(messages, n=80, seamless=False):
    body = {"model": "m", "messages": messages, "max_tokens": n, "temperature": 0, "reasoning_effort": "none"}
    h = {"Content-Type": "application/json", **({"X-Strata-Seamless": "1"} if seamless else {})}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), h), timeout=600))
    u = r["usage"]
    return (r["choices"][0]["message"].get("content") or "").strip(), u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), time.time() - t


def check(name, messages, want, **k):
    global bad
    text, n, cached, s = ask(messages, **k)
    ok = want.lower() in text.lower()
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name:16s} prompt {n:6d} cached {cached:6d} {s:6.2f} s  {text[:90]!r}", flush=True)
    messages.append({"role": "assistant", "content": text})


def user(*parts):
    return {"role": "user", "content": list(parts)}


def t(text):
    return {"type": "text", "text": text}


root = pathlib.Path(__file__).resolve().parents[2]
corpus = "\n\n".join((root / p).read_text() for p in ("ARCHITECTURE.md", "CORRECTNESS.md", "HARDWARE.md", "BENCHMARKS.md", "ROADMAP.md", "HANDOVER.md"))

if a.part == "sessions":
    A = [user(img("ocr.png"), t(corpus[:6000] + "\n\nWhat is the invoice number in the picture?"))]
    B = [user(img("ocr2.png"), t(corpus[6000:12000] + "\n\nWhat is the total due in the picture?"))]
    C = [{"role": "user", "content": corpus[12000:30000] + "\n\nWhat is 6 times 7? Number only."}]
    check("A first", A, "4471-B")
    check("B first", B, "742.60")
    check("C text", C, "42")
    A.append(user(t("And the total due? Amount only.")))
    check("A back", A, "318.25")
    B.append(user(t("And the pay-by date in the picture?")))
    check("B back", B, "2027-01-15")
    C.append(user(t("And times 2? Number only.")))
    check("C back", C, "84")
    # A with the picture swapped for one of the same size: nothing kept of A from the picture on may be used
    A2 = [user(img("ocr2.png"), A[0]["content"][1])] + A[1:3]
    A2[2] = user(t("What is the total due? Amount only."))
    check("A swapped", A2, "742.60")
    A.append(user(t("Now this one: which colour is at the top left?"), img("quadrants.png")))
    check("A second picture", A, "red")
    A.append(user(t("And what was the invoice number in the first picture?")))
    check("A first again", A, "4471-B")
else:
    facts = [("The code for the blue storage room is 7351.", "What is the code for the blue storage room?", "7351"),
             ("Mira's cat is called Biscuit.", "What is Mira's cat called?", "biscuit"),
             ("We ship on Thursday, not Friday.", "Which day do we ship?", "thursday")]
    msgs = [{"role": "system", "content": "You are a helpful assistant in a long working session. Answer briefly."}]
    pos, done_at = 0, None

    def status():
        return json.load(urllib.request.urlopen(a.url + "/v1/seamless", timeout=10))

    for turn in range(a.turns):
        chunk = (corpus * 4)[pos:pos + 7000]
        pos += 7000
        fact = facts[turn][0] + " Please remember this. " if turn < len(facts) else ""
        text = f"{fact}Here is the next part of the notes:\n\n{chunk}\n\nIn one sentence: what is this part about?"
        msgs.append(user(img("ocr.png"), t("This invoice belongs to the notes. " + text)) if turn == len(facts) + 1 else {"role": "user", "content": text})
        answer, n, cached, s = ask(msgs, 80, seamless=True)
        msgs.append({"role": "assistant", "content": answer})
        st = status()
        print(f"turn {turn:2d} prompt {n:6d} cached {cached:6d} {s:5.1f} s  compactions {st.get('compactions')} failed {st.get('failed')} job {(st.get('job') or {}).get('state')} rewritten {st.get('rewritten')}", flush=True)
        if st.get("compactions", 0) >= 1 and done_at is None:
            done_at = turn
        if done_at is not None:
            break
        time.sleep(8)
    for _, q, want in [("", "What is the total due on the invoice? Amount only.", "318.25")] + facts:
        msgs.append({"role": "user", "content": q})
        check("recall " + want, msgs, want, seamless=True)
    st = status()
    print("compactions", st.get("compactions"), "failed", st.get("failed"), "rewritten", st.get("rewritten"))
    bad += not st.get("compactions")
print("ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
