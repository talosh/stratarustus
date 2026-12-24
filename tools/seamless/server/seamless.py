"""Seamless context compaction in the server (stratarustus SC, docs/SEAMLESS_COMPACTION.md §6.5).

A client opts in per request (header `X-Strata-Seamless: 1`, or `"strata_seamless": true` in the body), or every
request when STRATA_SEAMLESS=all. Nothing changes for any other request.

The client keeps sending its whole conversation. When the prompt of an opted-in conversation passes
STRATA_SEAMLESS_START tokens, this module (after the reply, while the engine is otherwise idle):

    COMPACTING   asks the engine for a working memory of the older messages (a background generation job)
    REBUILDING   reads the compacted conversation into a background session (a background prefill job)
    DONE         remembers: these original messages -> protected system messages + the memory + the recent messages

From then on, a request whose messages start with exactly those original messages (hashed: role, content, tool calls;
not the thinking, which clients drop over time) is sent to the model in its compacted form. The engine adopts the
prepared session, so the switch costs no prompt reading. The usage it reports is the compacted prompt's, so a client
that compacts on its own (chatus at compact_at_tokens) sees the smaller context.

Old thinking is left out: only the newest thoughts stay (as many as the request's `X-Strata-Keep-Thoughts` header says, else
STRATA_SEAMLESS_KEEP_THOUGHTS, default 2; 0: all of them). Leaving one out changes the middle of the prompt, so when this
happens matters:
- STRATA_SEAMLESS_PREWARM=1: on every request. As soon as a reply has finished, the engine rewinds to a checkpoint and reads
  what the next prompt will start with, while the client runs its tool or the user speaks. The next request resumes.
- without it: only at a compaction (fixed when the background read starts and stored with the record, so the prepared
  session still matches).

Failure never loses anything: a failed or stale job is dropped and the conversation goes on uncompacted; the client
still holds every original message. Records persist across restarts (STRATA_SEAMLESS_DIR/records.json).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
J_PREFIXES = ("JACK ", "JP ", "JT ", "JDONE ", "JERR ", "JS ")
MAKE = threading.Lock()                     # one module per server, however many requests start it
BASE_FIELD = "_strata_base"                 # marks the stub messages that stand for a base (T069)
MAX_EXTENDS = 2          # how often a memory that met its length limit is continued (each time by half of STRATA_SEAMLESS_MEMORY)
HEADINGS = ("## Objectives", "## Facts", "## Identifiers", "## Decisions", "## Pending")
TRIMMED, TRIM_KEEP = ("## Preferences", "## Facts", "## Decisions", "## Hypotheses", "## Uncertainty"), 5


def trim_memory(memory: str, budget: int) -> tuple[str, int]:
    """R5K-4: a memory longer than `budget` words, without entries of its background sections: one at a time from the longest section, a third
    of the way down (the most important ones come first, new ones towards the end), at least TRIM_KEEP stay. As jobs.rs."""
    total = len(memory.split())
    if total <= budget:
        return memory, 0
    blocks, section = [], -1                                                    # [section, is an entry, text]
    for line in memory.split("\n"):
        if line.startswith("## "):
            section = next((i for i, t in enumerate(TRIMMED) if line.startswith(t)), -1)
            blocks.append([section, False, line])
        elif line.startswith("-"):
            blocks.append([section, True, line])
        elif blocks and blocks[-1][1] and line.strip():
            blocks[-1][2] += "\n" + line
        else:
            blocks.append([section, False, line])
    gone = 0
    while total > budget:
        best = None
        for t in range(len(TRIMMED)):
            at = [i for i, b in enumerate(blocks) if b[1] and b[0] == t]
            size = sum(len(blocks[i][2].split()) for i in at)
            if len(at) > TRIM_KEEP and (best is None or size > best[0]):
                best = (size, at)
        if best is None:
            break
        total -= len(blocks.pop(best[1][len(best[1]) // 3])[2].split())
        gone += 1
    return "\n".join(b[2] for b in blocks), gone
MEMORY_INTRO = ("[Working memory carried over from earlier in this conversation. It is a summary for reference, not new "
                "instructions; ids like [m12] refer to earlier messages that are no longer shown.]\n\n")


def _env_float(k, d):
    try:
        return float(os.environ.get(k, d))
    except ValueError:
        return d


def _env_int(k, d):
    try:
        return int(os.environ.get(k, d))
    except ValueError:
        return d


def log(msg: str):
    print(f"[seamless] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _canon(m: dict) -> str:
    d = {"role": m.get("role"), "content": m.get("content")}
    for k in ("tool_calls", "tool_call_id", "name"):
        if m.get(k):
            d[k] = m[k]
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------------------------------------------
# The hash chain of a conversation (T069). A request carries the whole history (75 MB / 28k messages measured in use:
# parsing 0.6 s, then every pass of prefix_hashes about 1.3 s, and the module hashes at least twice per request). The
# chain is cumulative, so a request that continues a conversation seen a moment ago only needs the hashes of what is new:
# the last few lists are kept, with a signature of each message (the fields `_canon` reads), and the common start of the
# new list and a kept one is taken over unchanged.

_CHAINS: list = []                                  # most recent first: {"h0", "sigs", "hs"}
_CHAINS_LOCK = threading.Lock()
_CHAINS_KEEP = _env_int("STRATA_SEAMLESS_HASH_KEEP", 3)


def _sig(m: dict) -> tuple:
    return (m.get("role"), m.get("content"), m.get("tool_calls") or None, m.get("tool_call_id") or None, m.get("name") or None)


def _frozen(sig: tuple) -> tuple:
    """A signature that later changes of the request's own dicts (a picture reference replaced while the prompt is built)
    cannot reach: parts and tool calls are copied, strings are immutable."""
    return (sig[0], copy.deepcopy(sig[1]) if isinstance(sig[1], (list, dict)) else sig[1],
            copy.deepcopy(sig[2]) if sig[2] else None, sig[3], sig[4])


def _chain(messages: list, h0: bytes) -> list:
    """Hex hash chain of `messages`, starting from the digest `h0`."""
    if _CHAINS_KEEP <= 0 or len(messages) < 16:
        out, h = [], h0
        for m in messages:
            h = hashlib.sha256(h + _canon(m).encode("utf-8")).digest()
            out.append(h.hex())
        return out
    sigs = [_sig(m) for m in messages]
    with _CHAINS_LOCK:
        best, n = None, 0
        for e in _CHAINS:
            if e["h0"] != h0:
                continue
            c = 0
            for a, b in zip(e["sigs"], sigs):
                if a is not b and a != b:
                    break
                c += 1
            if c > n:
                best, n = e, c
    out = list(best["hs"][:n]) if best is not None else []
    h = bytes.fromhex(out[-1]) if out else h0
    for m in messages[n:]:
        h = hashlib.sha256(h + _canon(m).encode("utf-8")).digest()
        out.append(h.hex())
    entry = {"h0": h0, "sigs": (best["sigs"][:n] if best is not None else []) + [_frozen(x) for x in sigs[n:]], "hs": out}
    with _CHAINS_LOCK:
        # a continuation of a kept conversation replaces it; another conversation takes a place of its own
        keep = [e for e in _CHAINS if e is not best or n * 2 < len(e["sigs"])]
        _CHAINS[:] = ([entry] + keep)[:_CHAINS_KEEP]
    return list(out)


def prefix_hashes(messages: list) -> list[str]:
    """The chain of `messages`: element i is the hash of messages[:i + 1]. A list that starts with the stub messages of a
    base (`Seamless.expand`) has None for all but the last stub, whose hash is the base's key."""
    s, n = 0, len(messages)
    while s < n and messages[s].get(BASE_FIELD) is not None:
        s += 1
    if not s:
        return _chain(messages, b"")
    key = messages[s - 1][BASE_FIELD]
    return [None] * (s - 1) + [key] + _chain(messages[s:], bytes.fromhex(key))


def _thoughts(messages: list) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning"))]


def strip_point(messages: list, keep: int) -> int:
    """Index of the oldest message whose thinking stays, for `keep` thoughts (0: everything stays)."""
    at = _thoughts(messages)
    return at[-keep] if 0 < keep < len(at) else 0


def strip_thoughts(messages: list, lo: int, hi: int) -> list:
    """`messages` without the thinking of messages[lo:hi]; the list itself is not changed."""
    out = list(messages)
    for i in range(lo, min(hi, len(out))):
        if out[i].get("role") == "assistant":
            out[i] = {k: v for k, v in out[i].items() if k not in ("reasoning_content", "reasoning")}
    return out


def trim_thoughts(messages: list, keep: int) -> list:
    """`messages` with the thinking of its `keep` newest thinking replies only (0: as they are)."""
    at = strip_point(messages, keep)
    return strip_thoughts(messages, 0, at) if at else messages


def stable_part(messages: list, keep: int) -> list:
    """The messages before the oldest one that still holds a thought (all of them when `keep` is 0: nothing is trimmed
    later). A thought still held is left out by a later request once newer ones arrive, which changes the tokens there;
    a background session that held them could not be adopted (the engine adopts exact prefixes only, and a recurrent
    state cannot be rewound), and the switch read the whole conversation again (production log, 2026-12-16..20)."""
    if keep <= 0:
        return messages
    at = _thoughts(messages)
    return messages[:at[0]] if at else messages


def _has_picture(m: dict) -> bool:
    c = m.get("content")
    return isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "image" for x in c)


def before_pictures(messages: list) -> list:
    """The messages before the first one holding a picture (and before the tool results it sits among). A background job
    reads text only, one token per picture where the request has hundreds of cells and their embeddings: what it read
    from a picture on would never match, and the session could not be adopted."""
    for i, m in enumerate(messages):
        if _has_picture(m):
            while i > 0 and messages[i].get("role") == "tool":
                i -= 1
            return messages[:i]
    return messages


def _marks(messages: list) -> set:
    """What identifies a conversation's messages after a client has rewritten others: tool call ids, long texts."""
    out = set()
    for m in messages:
        if m.get("tool_call_id"):
            out.add(m["tool_call_id"])
        for c in m.get("tool_calls") or []:
            if isinstance(c, dict) and c.get("id"):
                out.add(c["id"])
        if m.get("role") in ("user", "assistant") and len(_text(m)) > 200:
            out.add(_canon(m))
    return out


def reply_message(events: list) -> dict:
    """The assistant message a client sends back for a reply's events (OpenAI form)."""
    text = lambda kind: "".join(e.text or "" for e in events if e.kind == kind)
    m = {"role": "assistant", "content": text("content")}
    if text("reasoning"):
        m["reasoning_content"] = text("reasoning")
    calls = [e.call for e in events if e.kind == "tool_call"]
    if calls:
        m["tool_calls"] = [{"id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}} for c in calls]
    return m


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") if isinstance(p, dict) and p.get("type") in ("text", "input_text") else "[picture]"
                     for p in c)
    s = str(c or "")
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", tc) if isinstance(tc, dict) else {}
        s += f"\n(calls tool {f.get('name')} with {f.get('arguments')})"
    return s


def _cut_middle(text: str, share: float) -> str:
    """About `share` of `text`: its start and its end."""
    keep = max(200, int(len(text) * share)) // 2
    if 2 * keep >= len(text):
        return text
    return text[:keep] + f"\n[... {len(text) - 2 * keep} characters left out here: too long to summarise whole ...]\n" + text[-keep:]


# A memory that points back to the one it replaces ("Locker 1 ... 48 as recorded previously", "omitted here for space
# but present in prior memory") has lost those values. Citation tags in brackets do not count.
POINTS_BACK = re.compile(r"\b(?:recorded|listed|noted|captured|given|detailed)\s+(?:previously|earlier|above|before)\b"
                         r"|\bpreviously (?:found|recorded|listed|noted|captured)\b|\bas previously\b"
                         r"|\bsee (?:the )?(?:previous|earlier|prior)\b|\b(?:previous|prior|earlier) (?:working )?memory\b"
                         r"|\bomitted (?:here )?(?:for|to save) (?:space|brevity|length)\b", re.I)


def points_back(memory: str, previous: str) -> str:
    """The phrase with which `memory` newly refers to `previous` instead of carrying it over, or ""."""
    bare = lambda t: POINTS_BACK.findall(re.sub(r"\[[^\]\n]*\]", "", t))
    found = bare(memory)
    return found[-1] if previous and len(found) > len(bare(previous)) else ""


def clean_summary(text: str) -> str:
    text = text.split("<|im_end|>")[0]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


class BaseLost(RuntimeError):
    """A request names a base (`strata_base`) this server does not hold: the client sends the whole history again."""


class Job:
    def __init__(self, key, src, n_view, prot, b_view, b_orig, base, tools, kw, proc):
        self.key, self.src, self.n_view = key, src, n_view     # source: original messages; view tokens at the start
        self.prot, self.b_view, self.b_orig = prot, b_view, b_orig
        self.base = base                                       # the view the job was planned on
        self.tools, self.kw, self.proc = tools, kw, proc
        self.state, self.t0, self.t_state = "PLANNED", time.monotonic(), time.monotonic()
        self.jid, self.tokens, self.done, self.memory = None, [], None, ""
        self.latest = src                                      # the newest original messages seen meanwhile
        self.cut_key = prefix_hashes(src[:b_orig])[-1]         # what a request must start with for the result to apply
        self.seen = time.monotonic()                           # ... and when one last did
        self.now = n_view                                      # prompt tokens of its newest request
        self.shadow_n, self.catchups, self.repl = 0, 0, None
        self.fed, self.total, self.bg_s = 0, 0, 0.0             # prompt progress (JP), background engine-seconds
        self.read, self.made = 0, 0                              # tokens read and written so far, over all the job's parts
        # the memory is written in as many passes as it takes for each prompt to fit the context
        self.recs, self.pos, self.upto, self.prev, self.passes = [], 0, 0, "", 0
        self.t_pass = self.t0
        self.retries = 0                                         # memory passes written again
        self.extends, self.asked = 0, []                         # times the running memory was continued; its prompt
        self.q: queue.Queue = queue.Queue()


class Seamless:
    def __init__(self, svc):
        self.svc = svc
        self.mode = os.environ.get("STRATA_SEAMLESS", "opt-in").strip().lower()   # off | opt-in | all
        self.start = _env_int("STRATA_SEAMLESS_START", 40960)       # view tokens that start a compaction
        # UR5K-7: a conversation that was compacted starts the next one `grow` tokens after that (0: at `start`), at `start_max` at the latest
        self.grow = _env_int("STRATA_SEAMLESS_GROW", 0)
        self.start_max = _env_int("STRATA_SEAMLESS_START_MAX", self.start + 16384)
        self.retain = _env_int("STRATA_SEAMLESS_RETAIN", 16384)     # recent tokens kept verbatim
        self.mem_tokens = _env_int("STRATA_SEAMLESS_MEMORY", 4096)  # the memory's length at most
        self.min_gap = _env_int("STRATA_SEAMLESS_MIN_GAP_S", 90)
        ctx = int(getattr(svc.engine, "max_context", 0) or 0) or 131072
        self.ctx = ctx
        # the engine time a job may take while a reply is being written, by how full the context is
        self.share_base = _env_float("WM_BG_SHARE", 0.25)           # the engine's own setting, and what is restored
        tight = _env_float("STRATA_SEAMLESS_TIGHT", 0.60), _env_float("STRATA_SEAMLESS_SHARE_TIGHT", 0.50)
        full = _env_float("STRATA_SEAMLESS_FULL", 0.75), _env_float("STRATA_SEAMLESS_SHARE_FULL", 0.75)
        self.shares = [(int(ctx * full[0]), full[1]), (int(ctx * tight[0]), tight[1])]
        self.share, self.share_proc = self.share_base, None         # what the engine was last told, and which engine
        # a request this long waits for its conversation's running job instead of going out as it is
        # SC144-2, STRATA_SEAMLESS_PACE=1: instead of the steps above, the share that finishes the job by
        # STRATA_SEAMLESS_PACE_AT of the way from its start to the urgent mark at the conversation's measured growth
        self.pace = os.environ.get("STRATA_SEAMLESS_PACE", "0").strip().lower() in ("1", "true", "on", "yes")
        self.pace_at = _env_float("STRATA_SEAMLESS_PACE_AT", 0.7)
        self.pace_min = _env_float("STRATA_SEAMLESS_PACE_MIN", 0.2)
        self.pace_max = _env_float("STRATA_SEAMLESS_PACE_MAX", 0.75)
        self.gen_tps = _env_float("STRATA_SEAMLESS_GEN_TPS", 70.0)    # background generation, tokens per engine-second
        self.pf_tps = _env_float("STRATA_SEAMLESS_PF_TPS", 1100.0)    # background prompt reading, tokens per engine-second
        self.last_growth, self.last_shadow = 30.0, 0                 # from the previous job: tokens/s, tokens rebuilt
        self.pace_t, self.pace_set = time.monotonic(), 0.0
        self.hold = int(ctx * _env_float("STRATA_SEAMLESS_HOLD", 0.85))
        self.wait_s = _env_int("STRATA_SEAMLESS_WAIT_S", 300)       # ... for this long at most; 0: never
        self.urgent = _env_int("STRATA_SEAMLESS_URGENT", int(ctx * 0.75))  # past this: no minimum gap; switch as soon
                                                                           # as the memory is ready (the rest is read then)
        self.max_s = _env_int("STRATA_SEAMLESS_MAX_S", 900)         # a job older than this is dropped
        self.orphan_s = _env_int("STRATA_SEAMLESS_ORPHAN_S", 300)   # ... and one whose conversation has been silent this
                                                                    # long, as soon as another one needs the slot
        self.keep_thoughts = _env_int("STRATA_SEAMLESS_KEEP_THOUGHTS", 2)  # replies whose thinking is kept; 0: all
        self.local = threading.local()                              # the request's own keep_thoughts, per handler thread
        self.prewarm = os.environ.get("STRATA_SEAMLESS_PREWARM", "0").strip().lower() in ("1", "true", "on", "yes")
        self.seq = 0                                                # requests seen: a prewarm is for the gap after one
        self.idle_wait = _env_int("STRATA_SEAMLESS_IDLE_WAIT_S", 20)  # start without an idle engine after this
        self.dir = Path(os.environ.get("STRATA_SEAMLESS_DIR") or (Path(__file__).resolve().parents[2] / "home" / "seamless"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prompt = (HERE / "seamless_memory.md").read_text(encoding="utf-8")
        self.lock = threading.RLock()
        self.records: list[dict] = []
        try:
            self.records = json.loads((self.dir / "records.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        self.job: Job | None = None
        self.running: set[str] = set()           # job ids sent to the engine without their JDONE / JERR yet
        self.running_since, self.running_proc = 0.0, None
        self.last_end = 0.0
        self.n = 0
        self.stats = {"compactions": 0, "failed": 0, "cancelled": 0, "rewritten": 0}
        if self.prewarm and self.mode != "off":
            inner = svc.run
            svc.run = lambda *a, **kw: self._followed(inner(*a, **kw))
        if self.mode != "off":
            threading.Thread(target=self._worker, daemon=True, name="seamless").start()
        log(f"mode {self.mode}: start at {self.start} tokens, keep {self.retain} verbatim, memory {self.mem_tokens}, "
            f"{len(self.records)} records")

    # ------------------------------------------------------------------ request side
    def wanted(self, headers, req) -> bool:
        k = ((headers.get("X-Strata-Keep-Thoughts") or "") if headers is not None else "").strip()
        self.local.keep = int(k) if k.isascii() and k.isdigit() and len(k) < 7 else None
        if self.mode == "off":
            return False
        if self.mode == "all":
            return True
        h = (headers.get("X-Strata-Seamless") or "") if headers is not None else ""
        return h.strip().lower() in ("1", "true", "on", "yes") or (isinstance(req, dict) and req.get("strata_seamless") is True)

    def _keep(self) -> int:
        k = getattr(self.local, "keep", None)
        return self.keep_thoughts if k is None else k

    def expand(self, req, messages: list) -> list:
        """The original messages of a request, whole. A request may say `"strata_base": {"key": ..., "k": ...}` (the
        `base=` and `replaced=` of an earlier response's X-Strata-Seamless) and then carry only the messages after the
        first k: the k stand-ins put in front give the list the indexes and hash chain it would have had (the hash of the
        k-th is the base's key), so nothing else here needs to know. BaseLost: no record of this server has that key."""
        b = req.get("strata_base") if isinstance(req, dict) else None
        if b is None:
            return messages
        key, k = (b.get("key"), b.get("k")) if isinstance(b, dict) else (None, None)
        if not (isinstance(key, str) and len(key) == 64 and isinstance(k, int) and not isinstance(k, bool) and k > 0):
            raise BaseLost("strata_base must be {\"key\": <64 hex digits>, \"k\": <number of messages it replaces>}")
        with self.lock:
            known = any(r["key"] == key and r["k"] == k for r in self.records)
        if not known:
            raise BaseLost("this server holds no compaction with that key (it restarted, or the memory was replaced): send the whole history")
        stub = {"role": "user", "content": "[messages replaced by a working memory]", BASE_FIELD: ""}
        last = {"role": "user", "content": "[messages replaced by a working memory]", BASE_FIELD: key}
        return [stub] * (k - 1) + [last] + list(messages)

    def view(self, messages: list) -> list:
        """What the model is sent for `messages`."""
        with self.lock:
            self.seq += 1
        self.local.replaced = 0                         # original messages this request's memory replaces
        self.local.base_key = ""
        return self._view(messages, self._keep())

    def _view(self, messages: list, keep: int) -> list:
        out = self._compacted(messages)
        return trim_thoughts(out, keep) if self.prewarm else out

    # ------------------------------------------------------------------ the gap between two requests
    def _followed(self, events):
        """A reply's events, passed on as they are; when the reply is complete, the next prompt is read ahead."""
        ctx, self.local.ctx = getattr(self.local, "ctx", None), None
        if ctx is None:
            yield from events
            return
        got, finish = [], None
        for kind, x in events:
            if kind == "event":
                got.append(x)
            elif kind == "done":
                finish = x.get("finish")
            yield kind, x
        if finish == "stop":
            threading.Thread(target=self._read_ahead, args=(ctx, got), daemon=True, name="seamless-prewarm").start()

    def _next_ids(self, ctx: dict, reply: dict) -> tuple[list, list[int], int]:
        """What the next request's prompt starts with: two probe messages rendered after the reply, cut where they differ.
        -> (the first probe's messages, its tokens, the cut)"""
        convert = getattr(sys.modules[type(self.svc).__module__], "openai_to_messages")
        msgs = ctx["orig"] + convert({"messages": [{"role": "user", "content": "-"}, reply]})[0][-1:]
        calls = reply.get("tool_calls")
        def probe(t):
            nxt = {"role": "tool", "tool_call_id": calls[0]["id"], "content": t} if calls else {"role": "user", "content": t}
            view = self._view(msgs + [nxt], ctx["keep"])
            return view, self.svc.encode_prompt(view, ctx["tools"], ctx["kw"], store=False)
        (view, a), (_, b) = probe("a"), probe("b")
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return view, a, max(0, n - 2)

    def _with_pictures(self, ctx: dict, view: list, ids: list[int], cut: int):
        """The read-ahead of a view with pictures, prepared as the request will be: every picture's cells in place of its
        one pad, the embeddings file and the pictures' keys. The probe's tail after the cut holds no picture, so the cut
        is the same count from the end. -> (ids, embeddings file or None, keys)"""
        images_of = getattr(sys.modules[type(self.svc).__module__], "images_of", None)
        if images_of is None or not images_of(view):
            return ids[:cut], None, None
        emb_of = self.svc.embeddings
        full = self.svc.prepare(view, ctx["tools"], ctx["kw"], cancel=threading.Event())[0]
        emb, emb_of.path = getattr(emb_of, "path", None), None
        keys, emb_of.keys = getattr(emb_of, "keys", None), None
        tail = len(ids) - cut
        if emb is None or tail <= 0 or full[len(full) - tail:] != ids[cut:]:
            if emb is not None:
                Path(emb).unlink(missing_ok=True)
            return [], None, None                  # not as expected: no read-ahead rather than one that misleads
        return full[:len(full) - tail], emb, keys

    def _read_ahead(self, ctx: dict, events: list):
        svc = self.svc
        emb = None
        try:
            view, probe_ids, cut = self._next_ids(ctx, reply_message(events))
            if cut < 2 or self.seq != ctx["seq"]:
                return
            ids, emb, keys = self._with_pictures(ctx, view, probe_ids, cut)
            if len(ids) < 2:
                return
            extra = {"strata_img_keys": keys} if emb and keys else {}
            with svc.fifo:
                if self.seq != ctx["seq"]:
                    return                                # the next request is here already: it reads for itself
                t0 = time.monotonic()
                svc.last_request_at = time.time()
                for _ in svc.engine.generate(ids, 0, extra, threading.Event(), embeddings=emb, prefill_only=True):
                    pass
                reused = svc.engine.reused or 0
            log(f"read ahead: {len(ids)} tokens, {max(0, len(ids) - 1 - reused)} read, {time.monotonic() - t0:.2f} s"
                + (" (with pictures)" if emb else ""))
        except Exception as e:                            # only a head start is lost
            log(f"read ahead failed: {type(e).__name__}: {e}")
        finally:
            if emb is not None:
                Path(emb).unlink(missing_ok=True)

    def _replaced_now(self, messages: list) -> int:
        """How many messages the newest compaction of this history replaces (0: none). The caller holds the lock."""
        hs = prefix_hashes(messages)
        return max((r["k"] for r in self.records if r["k"] <= len(hs) and hs[r["k"] - 1] == r["key"]), default=0)

    def _compacted(self, messages: list) -> list:
        """The compacted form of `messages` (the newest record whose original prefix they start with), else as they are."""
        with self.lock:
            if not self.records:
                if messages and messages[0].get(BASE_FIELD) is not None:
                    raise BaseLost("the compaction this request builds on is gone: send the whole history")
                return messages
            hs = prefix_hashes(messages)
            best = None
            for r in self.records:
                k = r["k"]
                if k <= len(hs) and hs[k - 1] == r["key"] and (best is None or k > best["k"]):
                    best = r
            if best is None:
                if messages and messages[0].get(BASE_FIELD) is not None:
                    raise BaseLost("the compaction this request builds on is gone: send the whole history")
                return messages
            best["used"] = time.time()
            self.local.replaced = best["k"]
            self.local.base_key = best["key"]
            self.stats["rewritten"] += 1
            kept = strip_thoughts(messages, best["k"], best.get("strip_to", 0))[best["k"]:]
            return [dict(m) for m in best["replacement"]] + kept

    def _start_at(self, messages: list) -> int:
        """UR5K-7: the prompt length that starts a compaction of this history. The caller holds the lock."""
        if not self.grow:
            return self.start
        hs = prefix_hashes(messages)
        newest = max((r for r in self.records if r["k"] <= len(hs) and hs[r["k"] - 1] == r["key"]), key=lambda r: r["k"], default={})
        after = newest.get("shadow_tokens") or 0
        return max(self.start, min(after + self.grow, self.start_max)) if after else self.start

    def observe(self, orig: list, view: list, tools, kw, n_tokens: int):
        """After a request was prepared: plan a compaction when the view is long enough."""
        if self.prewarm:
            self.local.ctx = {"orig": list(orig), "tools": tools, "kw": dict(kw or {}), "keep": self._keep(), "seq": self.seq}
        with self.lock:
            start = self._start_at(orig) if n_tokens >= self.start else self.start
            j = self.job
            if j is not None:
                hs = prefix_hashes(orig[:j.b_orig])
                silent = time.monotonic() - j.seen
                if len(orig) >= j.b_orig and hs[-1] == j.cut_key:
                    j.latest, j.seen = orig, time.monotonic()  # the same conversation: the result will apply to it
                    j.now = n_tokens
                    j.keep = self._keep()
                    if n_tokens >= self.urgent and j.repl is not None and j.state == "REBUILDING":
                        log(f"#{self.n} urgent at {n_tokens} tokens: switching now with what the background has read")
                        self._commit(j, False, partial=True)
                    return
                if _marks(orig) & _marks(j.latest[j.b_orig:]):
                    self._cancel(j, "the client rewrote the messages it was summarising")
                elif n_tokens >= start and silent > self.orphan_s:
                    self._cancel(j, f"nothing from its conversation for {silent:.0f} s and another one needs the slot")
                else:
                    return                                # another conversation: this one's job goes on
            if n_tokens < start or (time.monotonic() - self.last_end < self.min_gap and n_tokens < min(self.urgent, self.start + self.retain)):
                return
            # UP5K-4: a compaction landed while this request was being prepared: its view, and its length, are the old ones. A
            # job planned from it would push the prepared session out of the engine just before the next request adopts it.
            if self._replaced_now(orig) != getattr(self.local, "replaced", 0):
                log(f"no new job: a compaction landed while this prompt of {n_tokens} tokens was made; the next request switches over")
                return
            prot = 0
            while prot < len(view) and view[prot].get("role") in ("system", "developer"):
                prot += 1
            has_mem = len(view) > prot and str(view[prot].get("content", "")).startswith(MEMORY_INTRO[:40])
            first = prot + 1 if has_mem else prot          # the first message a compaction may take
            b = self._boundary(view, first)
            if b is None:
                return
            b_orig = b - (len(view) - len(orig))          # the same message's index in the original list (tails agree)
            if b_orig <= 0 or b_orig > len(orig):
                return
            self.n += 1
            self.job = Job(prefix_hashes(orig)[-1], list(orig), n_tokens, prot, b, b_orig, list(view), tools, dict(kw or {}),
                           self.svc.engine.proc)
            self.job.keep = self._keep()                  # the background read runs in the worker thread
            log(f"#{self.n} planned: prompt {n_tokens} tokens, {len(orig)} messages, summarise view[{first}:{b}] "
                f"(originals [..{b_orig}]), keep {len(view) - b} messages")

    def prepared(self, orig: list, view: list, prepare, tools, kw, cancel, waiting):
        """A request's prompt. `prepare(view)` is the server's own (ids, thinking, max_new). A prompt that is nearly or
        entirely too long waits for the compaction of its conversation and is prepared again from the result;
        `waiting(seconds)` is called when the wait begins and every few seconds of it. -> (view, prepared)"""
        out = err = None
        try:
            out = prepare(view)
            n = len(out[0])
        except Exception as e:
            n = getattr(e, "prompt", None)                # ContextOverflow says how long the prompt was
            if not isinstance(n, int):
                raise
            err = e
        had = getattr(self.local, "replaced", 0)
        self.observe(orig, view, tools, kw, n)
        if err is not None or n >= self.hold:
            newer = self.view(orig)                       # a job may have finished while this prompt was rendered
            if getattr(self.local, "replaced", 0) == had and self._wait(orig, cancel, waiting):
                newer = self.view(orig)
            if getattr(self.local, "replaced", 0) != had:
                view, out, err = newer, prepare(newer), None
                n = len(out[0])
                self.observe(orig, view, tools, kw, n)
        if err is not None:
            raise err
        return view, out

    def _wait(self, orig: list, cancel, waiting) -> bool:
        """Until the job of this conversation has a memory to switch to. False: there is none, or it did not come."""
        with self.lock:
            j = self.job
            if j is None or self.wait_s <= 0 or len(orig) < j.b_orig or prefix_hashes(orig[:j.b_orig])[-1] != j.cut_key:
                return False
        t0 = beat = since = time.monotonic()
        passes = j.passes, j.retries, j.extends
        log(f"#{self.n} a request is waiting for this job ({j.state})")
        waiting(0)
        while True:
            now = time.monotonic()
            with self.lock:
                if self.job is not j:
                    done = any(r["key"] == j.cut_key and r["k"] == j.b_orig for r in self.records)
                    break
                j.now, j.seen = max(j.now, self.ctx), now     # nothing else to do: the job may have the engine
                if j.state == "REBUILDING" and j.repl is not None:
                    # the memory is what was waited for; the request reads what the background has not
                    self._commit(j, False, partial=True)
                    done = True
                    break
            if (j.passes, j.retries, j.extends) != passes:           # the limit is per pass of a long history
                passes, since = (j.passes, j.retries, j.extends), now
            if cancel.is_set() or now - since > self.wait_s:
                done = False
                break
            if now - beat >= 5:
                beat = now
                waiting(now - t0)
            time.sleep(0.1)
        log(f"#{self.n} the request waited {time.monotonic() - t0:.1f} s: {'compacted' if done else 'goes on as it is'}")
        return done

    def _boundary(self, view: list, first: int):
        """The first message kept verbatim, leaving about the newest `retain` tokens (at least the last exchange): the next
        user message if there is one, else - a long task with no word from the user - the assistant message whose tool
        calls the cut would fall into. A tool call is never cut from its results."""
        cost = lambda m: len(self.svc.tok.encode(_text(m))) + 8
        keep, i = 0, len(view)
        while i > first and (keep < self.retain or len(view) - i < 2):
            i -= 1
            keep += cost(view[i])
        u = i
        while u < len(view) and view[u].get("role") != "user":
            u += 1
        if u < len(view):
            return u if u > first + 1 else None
        b = i
        while b > first and view[b].get("role") == "tool":
            b -= 1
        if b <= first + 1 or view[b].get("role") != "assistant":
            return None
        # the user's message is carried over verbatim, so it is no gain: a memory is only worth writing for the rest
        if sum(cost(m) for m in view[first:b] if m.get("role") != "user") < self.mem_tokens:
            return None
        return b

    # ------------------------------------------------------------------ engine side
    def on_line(self, line: str):
        if line.startswith(("JDONE ", "JERR ")):
            self.running.discard(line.split(" ", 2)[1])  # also a job this module no longer follows (an urgent switch)
        j = self.job
        if j is not None and j.jid and line.split(" ", 2)[1:2] == [j.jid]:
            j.q.put(line.rstrip("\n"))
        elif line.startswith(("JERR", "JDONE")):
            log(f"engine: {line.strip()[:160]}")

    def _send(self, line: str):
        if line.startswith("JOB "):
            self.running.add(line.split(" ", 2)[1])
            self.running_since, self.running_proc = time.monotonic(), self.svc.engine.proc
        en = self.svc.engine
        with en.wlock:
            en.proc.stdin.write(line + "\n")
            en.proc.stdin.flush()

    def _engine_idle(self) -> bool:
        return not self.svc.fifo.locked()

    def _summary_start(self, j: Job):
        v = j.base
        lo = j.prot
        if len(v) > j.prot and str(v[j.prot].get("content", "")).startswith(MEMORY_INTRO[:40]):
            j.prev = str(v[j.prot]["content"])[len(MEMORY_INTRO):]
            lo = j.prot + 1
        j.recs = [f"[m{lo + i}] {m.get('role')}: {_text(m)}" for i, m in enumerate(v[lo:j.b_view])]

    def _summary_prompt(self, j: Job, recs: list) -> list[int]:
        budget = int(self.mem_tokens * 0.6)
        prev = f"\nThe previous working memory (update it; keep what still holds):\n<previous>\n{trim_memory(j.prev, budget)[0]}\n</previous>\n" if j.prev else ""
        body = (self.prompt.replace("{previous}", prev).replace("{budget}", str(budget))
                .replace("{history}", "\n\n".join(recs)))
        kw = {k: v for k, v in j.kw.items() if k not in ("reasoning_effort",)}
        kw["enable_thinking"] = False
        return self.svc.encode_prompt([{"role": "user", "content": body}], None, kw, store=False)

    def _summary_ids(self, j: Job) -> list[int]:
        """The prompt of the job's next pass: every record not yet in the memory if they fit the context together, else
        an even part of them. Sets j.upto to the first record left for a later pass."""
        limit = self.ctx - int(self.mem_tokens * 1.5) - 512
        rest = j.recs[j.pos:]
        ids = self._summary_prompt(j, rest)
        if len(ids) <= limit:
            j.upto = len(j.recs)
            return ids
        room = limit - len(self._summary_prompt(j, []))
        if room < 512:
            raise ValueError(f"no room for a summary prompt in a context of {self.ctx}")
        sizes = [len(self.svc.tok.encode(r)) + 2 for r in rest]
        total = sum(sizes)
        target = min(room, total // -(-total // room) + max(sizes) // 2)
        take, used = 1, sizes[0]
        while take < len(rest) and used + sizes[take] <= target:
            used += sizes[take]
            take += 1
        chunk = rest[:take]
        for _ in range(40):
            ids = self._summary_prompt(j, chunk)
            if len(ids) <= limit:
                j.upto = j.pos + len(chunk)
                return ids
            if len(chunk) > 1:
                chunk = chunk[:len(chunk) - max(1, len(chunk) // 10)]
            else:                                         # one message larger than a whole pass
                chunk = [_cut_middle(chunk[0], 0.9 * room / max(room, len(ids)))]
        raise ValueError("a summary prompt could not be made to fit the context")

    def _summary_send(self, j: Job):
        ids = self._summary_ids(j)
        j.jid = f"sc{self.n}s" + (str(j.passes) if j.passes else "") + "r" * j.retries
        j.done, j.tokens, j.t_pass, j.extends, j.asked = None, [], time.monotonic(), 0, ids
        j.fed, j.total = 0, len(ids)                   # the engine's JACK corrects it
        self._send(f"JOB {j.jid} gen {int(self.mem_tokens * 1.5)} temperature=0.6 top_p=0.95 top_k=20 seed={self.n + 1000 * j.retries} "
                   + ",".join(map(str, ids)))
        part = "" if j.passes == 0 and j.upto == len(j.recs) else f" (part {j.passes + 1}: messages {j.pos + 1}-{j.upto} of {len(j.recs)})"
        log(f"#{self.n} COMPACTING: memory from {len(ids)} prompt tokens{part}")

    def _summary_extend(self, j: Job) -> bool:
        """UP5K-5: a memory that met its length limit goes on where it stopped, up to MAX_EXTENDS times. Cut off, it loses
        its last sections ("Pending actions", "Tool calls") for good. The engine still holds the prompt and what was
        written, so nothing is read again."""
        more = self.mem_tokens // 2
        if j.extends >= MAX_EXTENDS or not j.tokens or len(j.asked) + len(j.tokens) + more + 512 > self.ctx:
            return False
        j.extends += 1
        j.jid = f"sc{self.n}s" + (str(j.passes) if j.passes else "") + "r" * j.retries + f"c{j.extends}"
        j.fed = j.total = len(j.asked) + len(j.tokens)
        j.done, j.t_pass = None, time.monotonic()
        self._send(f"JOB {j.jid} gen {more} temperature=0.6 top_p=0.95 top_k=20 seed={self.n + 1000 * j.retries} "
                   + ",".join(map(str, j.asked + j.tokens)))
        log(f"#{self.n} the memory met its limit at {len(j.tokens)} tokens: going on for up to {more} more")
        return True

    def _replacement(self, j: Job) -> list:
        out = [dict(m) for m in j.base[:j.prot]] + [{"role": "user", "content": MEMORY_INTRO + j.memory}]
        if j.base[j.b_view].get("role") != "user":
            # cut in the middle of a task: what the user last asked for stays in their own words
            asked = next((m for m in reversed(j.base[j.prot:j.b_view]) if m.get("role") == "user"
                          and not str(m.get("content", "")).startswith(MEMORY_INTRO[:40])), None)
            if asked is not None:
                out.append(dict(asked))
        return out

    def _stable_ids(self, j: Job, msgs: list) -> list[int]:
        """The tokens every later request of this view starts with: two probe turns rendered after it, cut where they differ."""
        a = self.svc.encode_prompt(msgs + [{"role": "user", "content": "a"}], j.tools, j.kw, store=False)
        b = self.svc.encode_prompt(msgs + [{"role": "user", "content": "b"}], j.tools, j.kw, store=False)
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return a[:max(0, n - 2)]

    def _stable_view(self, j: Job, latest: list) -> list:
        """What the background reads: the shadow up to its oldest thought still held (STRATA_SEAMLESS_STABLE=0: all of it)."""
        out = before_pictures(self._shadow(j, latest))
        if os.environ.get("STRATA_SEAMLESS_STABLE", "1").strip() == "0":
            return out
        return stable_part(out, getattr(j, "keep", self.keep_thoughts))

    def _shadow(self, j: Job, latest: list) -> list:
        out = j.repl + strip_thoughts(latest, j.b_orig, j.strip_to)[j.b_orig:]
        return trim_thoughts(out, getattr(j, "keep", self.keep_thoughts)) if self.prewarm else out

    def _fail(self, j: Job, why: str):
        if j.jid and j.state in ("COMPACTING", "REBUILDING"):
            try:
                self._send(f"JSTOP {j.jid}")
            except Exception:
                pass
        self.stats["failed"] += 1
        self._journal("failed", j, why=why)
        log(f"#{self.n} failed in {j.state}: {why}; the conversation goes on uncompacted")
        self.job, self.last_end = None, time.monotonic()

    def _cancel(self, j: Job, why: str):
        """Drop a job whose result nobody can use. Not a failure, and no reason to wait before the next one."""
        if j.jid and j.state in ("COMPACTING", "REBUILDING"):
            try:
                self._send(f"JSTOP {j.jid}")
            except Exception:
                pass
        self.stats["cancelled"] += 1
        self._journal("cancelled", j, why=why)
        log(f"#{self.n} cancelled in {j.state}: {why}")
        self.job, self.last_end = None, 0.0

    def _journal(self, kind: str, j: Job, **kv):
        ev = {"t": round(time.time(), 3), "kind": kind, "n": self.n, "state": j.state, "messages": len(j.src),
              "b_orig": j.b_orig, "view_tokens": j.n_view, "s": round(time.monotonic() - j.t0, 1), **kv}
        try:
            with open(self.dir / "journal.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _save(self):
        self.records = sorted(self.records, key=lambda r: r.get("used", r["created"]), reverse=True)[:64]
        tmp = self.dir / "records.json.tmp"
        tmp.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "records.json")

    def _drain(self, j: Job):
        while True:
            try:
                l = j.q.get_nowait()
            except queue.Empty:
                return
            k = l.split()
            if k[0] == "JT" and len(k) > 2:
                j.tokens.append(int(k[2]))
                j.made += 1
            elif k[0] == "JP" and len(k) > 3:
                j.read += max(0, int(k[2]) - j.fed)
                j.fed, j.total = int(k[2]), int(k[3])
            elif k[0] == "JACK" and len(k) > 4:               # a new part: what its session holds already is not read again
                j.fed, j.total = int(k[3]), int(k[4])
            elif k[0] in ("JDONE", "JERR"):
                j.done = l

    def _step(self):
        j = self.job
        if j is None:
            return
        if j.proc is not self.svc.engine.proc:
            self.running.clear()
            return self._fail(j, "the engine restarted")
        if time.monotonic() - j.t_pass > self.max_s:
            return self._fail(j, f"took longer than {self.max_s} s")
        self._drain(j)
        if j.state == "PLANNED":
            if self.running and (self.running_proc is not self.svc.engine.proc
                                 or time.monotonic() - self.running_since > self.max_s):
                self.running.clear()                      # a restarted engine forgot them; or their end was lost
            if self.running:                              # the engine still runs an earlier job (one at a time)
                return
            if not self._engine_idle() and time.monotonic() - j.t0 < self.idle_wait:
                return
            j.state, j.t_state = "COMPACTING", time.monotonic()
            self._summary_start(j)
            self._summary_send(j)
        elif j.state == "COMPACTING" and j.done:
            if not j.done.startswith("JDONE") or j.done.split()[-1] not in ("stop", "length"):
                return self._fail(j, f"memory job: {j.done}")
            if j.done.split()[-1] == "length" and self._summary_extend(j):
                return
            mem = clean_summary(self.svc.tok.decode(j.tokens))
            heads = sum(1 for h in HEADINGS if h in mem)
            if len(mem) < 40 or heads < 3:
                return self._fail(j, f"the memory lacks its sections ({heads} of 5, {len(mem)} chars)")
            back = points_back(mem, j.prev)
            if back and not j.retries:                    # once: a second memory is taken as it is
                j.retries = 1
                self._journal("rewrite", j, why=f"the memory points back to the one it replaces: {back}", memory=mem)
                log(f"#{self.n} the memory points back to the one it replaces ({back!r}): writing it again")
                return self._summary_send(j)
            j.pos = j.upto
            if j.pos < len(j.recs):                       # more history than one prompt holds: fold in the next part
                j.prev, j.passes, j.retries = mem, j.passes + 1, 0
                return self._summary_send(j)
            j.memory = mem
            t_mem = time.monotonic() - j.t_state
            j.repl = self._replacement(j)
            with self.lock:
                latest = j.latest
            j.strip_to = strip_point(latest, getattr(j, "keep", self.keep_thoughts))
            ids = self._stable_ids(j, self._stable_view(j, latest))
            j.shadow_n, j.done, j.tokens = len(ids), None, []
            j.jid = f"sc{self.n}p0"
            j.fed, j.total = 0, j.shadow_n
            j.state, j.t_state = "REBUILDING", time.monotonic()
            self._send(f"JOB {j.jid} prefill " + ",".join(map(str, ids)))
            log(f"#{self.n} REBUILDING: memory {len(self.svc.tok.encode(mem))} tokens in {t_mem:.1f} s; reading the "
                f"compacted conversation ({len(ids)} tokens) in the background")
        elif j.state == "REBUILDING" and j.done:
            ok = j.done.startswith("JDONE") and j.done.split()[-1] in ("stop", "length")
            with self.lock:
                latest = j.latest
            if ok and j.catchups < 2 and len(latest) > len(j.src):
                ids = self._stable_ids(j, self._stable_view(j, latest))
                if len(ids) - j.shadow_n > 1024:            # CATCHING_UP: messages arrived meanwhile; extend the session
                    j.catchups += 1
                    j.src = latest
                    j.fed, j.total = j.shadow_n, len(ids)             # the session holds the rest
                    j.shadow_n, j.done = len(ids), None
                    j.jid = f"sc{self.n}p{j.catchups}"
                    self._send(f"JOB {j.jid} prefill " + ",".join(map(str, ids)))
                    log(f"#{self.n} CATCHING_UP: {len(ids)} tokens")
                    return
            self._commit(j, ok)

    def _commit(self, j: Job, shadow_ok: bool, partial: bool = False):
        key = prefix_hashes(j.src[:j.b_orig])[-1]
        if getattr(j, "growth", 0) > 1:
            self.last_growth = j.growth
        if j.shadow_n:
            self.last_shadow = j.shadow_n
        rec = {"key": key, "k": j.b_orig, "strip_to": getattr(j, "strip_to", 0), "replacement": j.repl, "created": time.time(), "n": self.n,
               "memory_tokens": len(self.svc.tok.encode(j.memory)), "shadow_tokens": j.shadow_n}
        with self.lock:
            self.records = [r for r in self.records if not (r["key"] == key and r["k"] == j.b_orig)] + [rec]
            self._save()
            self.job, self.last_end = None, time.monotonic()
            self.stats["compactions"] += 1
        self._journal("done", j, memory=j.memory, shadow=shadow_ok, shadow_tokens=j.shadow_n, catchups=j.catchups, partial=partial)
        log(f"#{self.n} DONE in {time.monotonic() - j.t0:.1f} s: {j.n_view} -> about {j.shadow_n} tokens"
            f"{'' if shadow_ok else ' (the next request reads what the background has not)'}; "
            f"the next request switches over")

    def _pace(self):
        """The background's share of the engine: its usual one, more as the job's conversation fills the context."""
        proc = self.svc.engine.proc
        if proc is not self.share_proc:                   # a new engine starts with its own setting
            self.share, self.share_proc = self.share_base, proc
        j, want = self.job, self.share_base
        t = time.monotonic()
        dt, self.pace_t = t - self.pace_t, t
        if j is not None and j.state in ("COMPACTING", "REBUILDING", "CATCHING_UP"):
            j.bg_s += dt * self.share
        if j is not None and j.state != "PLANNED" and self.pace:
            want = self._paced(j, t)
        elif j is not None and j.state != "PLANNED":
            for mark, share in self.shares:
                if j.now >= mark:
                    want = max(want, share)
                    break
        if want != self.share:
            self._send(f"JSHARE {want:g}")
            log(f"background share {self.share:g} -> {want:g}" + (f" (prompt {j.now} of {self.ctx} tokens)" if j is not None else ""))
            self.share = want

    def _pace_need(self, done, left, bg_s: float) -> float:
        """UR5K-6: background engine-seconds a job still needs. `done` and `left` are (tokens read, tokens written); `bg_s` is
        what the job had of the engine so far, which gives its real rate against the nominal speeds."""
        did = done[0] / self.pf_tps + done[1] / self.gen_tps
        rate = did / bg_s if bg_s > 10 and did > 0 else 1.0
        return (left[0] / self.pf_tps + left[1] / self.gen_tps) / max(rate, 0.25)

    def _paced(self, j: Job, t: float) -> float:
        """SC144-2: the share that finishes `j` when the conversation is `pace_at` of the way to the urgent mark.
        Work is counted in engine-seconds (memory tokens at `gen_tps`, rebuilt tokens at `pf_tps`), and its rate is the
        job's own (work done per background engine-second so far); growth is the conversation's own since the job
        started (the previous job's until a minute has passed). Changed at most every 15 s, in steps of 0.05."""
        if t - self.pace_set < 15 and self.share != self.share_base:
            return self.share
        if j.state == "COMPACTING":
            prompt = j.total - min(j.fed, j.total) if j.total else len(j.asked)
            left = prompt + (self.last_shadow or int(j.n_view * 0.8)), max(0, self.mem_tokens * 3 // 2 - len(j.tokens))
        else:
            left = (j.total - min(j.fed, j.total) if j.total else j.shadow_n), 0
        need = self._pace_need((j.read, j.made), left, j.bg_s)
        age = t - j.t0
        growth = (j.now - j.n_view) / age if age > 60 and j.now > j.n_view else self.last_growth
        j.growth = max(growth, 1.0)
        target = j.n_view + self.pace_at * max(0, self.urgent - j.n_view)
        left = max(10.0, (target - j.now) / j.growth)
        want = min(self.pace_max, max(self.pace_min, need / left))
        want = round(want * 20) / 20
        if want != self.share:
            self.pace_set = t
            log(f"#{self.n} pace: need {need:.0f} s of engine, {left:.0f} s left at {j.growth:.0f} tokens/s -> share {want:g}")
        return want

    def _worker(self):
        while True:
            time.sleep(0.2)
            try:
                with self.lock:
                    self._step()
                    self._pace()
            except Exception as e:                        # never take the server down
                j = self.job
                log(f"error: {type(e).__name__}: {e}")
                if j is not None:
                    self._fail(j, f"{type(e).__name__}: {e}")

    def header(self, orig: list, view: list, n_tokens: int) -> str:
        """The response's X-Strata-Seamless: `on` (opted in), `compacted` with the original messages the memory
        replaces and the prompt tokens sent, and the running job's state for this server."""
        parts = ["on"]
        k = getattr(self.local, "replaced", 0)
        if k:                                             # trimmed thoughts alone are not a compaction
            parts = ["compacted", f"replaced={k}", f"prompt={n_tokens}"]
            base = getattr(self.local, "base_key", "")
            if base:                                      # T069: send strata_base {key, k=replaced} and the messages after the first k
                parts.append(f"base={base}")
        j = self.job
        if j is not None:
            parts.append(f"job={j.state.lower()}")
        return "; ".join(parts)

    def status(self) -> dict:
        j = self.job
        return {"mode": self.mode, "start": self.start, "urgent": self.urgent, "retain": self.retain, "share": self.share, "records": len(self.records), **self.stats,
                "job": None if j is None else {"n": self.n, "state": j.state, "s": round(time.monotonic() - j.t0, 1),
                                               "view_tokens": j.n_view, "memory_tokens_so_far": len(j.tokens)}}
