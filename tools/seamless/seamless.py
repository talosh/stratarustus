#!/usr/bin/env python3
"""SC-4: seamless context compaction over `strata-wm --serve` background sessions (docs/SEAMLESS_COMPACTION.md).

A `Session` is one logical conversation that survives any number of compactions. The model sees a *view* of it:

    protected prefix (system messages + tools: never summarised)
    + working memory (a structured summary of everything older, as data, cited by journal ids)
    + the recent messages, verbatim
    + the current turn

Everything said is appended to a journal (JSONL, append-only): the archive the memory cites and `recall` searches.

When the view grows past the policy's thresholds, compaction runs in the background while the conversation goes on:

    COMPACTING   JOB gen: the memory is written from the older region (+ the previous memory), as a separate session
    REBUILDING   JOB prefill: the replacement view is read into a background session (exact, from tokens)
    CATCHING_UP  JOB prefill again for messages that arrived meanwhile (the engine extends the same session)
    COMMITTING   at the next turn boundary the session switches to the new view; the engine adopts the prepared
                 session (only the new tail is read). Never in the middle of a reply, never with a tool call open.
    RECOVERY     a failed job leaves the current view as it was; retry after the minimum interval, or compact
                 synchronously when the urgent threshold is near.

The controller also rebalances: JSHARE raises the background share as the context approaches the urgent threshold,
and sets it back to the normal share after the commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE = Path(os.environ.get("STRATA_TERMINAL", "/nvme/stratarustus-prod/terminal"))
TOKENIZER = Path(os.environ.get("STRATA_TOKENIZER", "/nvme/stratarustus-prod/pack/tokenizer"))
POLICY_VERSION = "seamless-1"


# ----------------------------------------------------------------------------------------------------------- engine
class Engine:
    """`strata-wm --serve` with its output split: J lines to the job they belong to, the rest to the foreground."""

    def __init__(self, argv: list[str], env: dict, log: str):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True,
                                  bufsize=1, env=env)
        self.fg: queue.Queue = queue.Queue()
        self.stat_q: queue.Queue = queue.Queue()
        self.jobs: dict[str, queue.Queue] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        self.info = self._fg_until(lambda l: l.startswith("READY"), 1200)[-1]

    def _read(self):
        for raw in self.p.stdout:
            t, l = time.monotonic(), raw.rstrip("\n")
            k = l.split(" ", 2)
            if k[0] == "JS":
                self.stat_q.put(l)
            elif k[0] in ("JACK", "JP", "JT", "JDONE", "JERR") and len(k) > 1:
                with self.lock:
                    q = self.jobs.setdefault(k[1], queue.Queue())
                q.put((t, l))
            else:
                self.fg.put((t, l))
        self.fg.put((time.monotonic(), None))

    def send(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _fg_until(self, pred, timeout=3600, keep=None):
        out, end = [], time.monotonic() + timeout
        while True:
            t, l = self.fg.get(timeout=max(1, end - time.monotonic()))
            if l is None:
                raise RuntimeError("the engine ended")
            out.append(l)
            if keep is not None:
                keep.append((t, l))
            if pred(l):
                return out

    def gen(self, ids: list[int], max_new: int, keys: str = "") -> dict:
        """A foreground request: tokens with their arrival times, RESUME, DONE."""
        log: list = []
        t0 = time.monotonic()
        self.send(f"GEN {max_new} {keys} " + ",".join(map(str, ids)))
        self._fg_until(lambda l: l.startswith(("DONE ", "ERR")), keep=log)
        toks = [(t, int(l.split()[1])) for t, l in log if l.startswith("T ")]
        resume = next((int(l.split()[1]) for _, l in log if l.startswith("RESUME ")), 0)
        first = toks[0][0] if toks else None
        return {"ids": [x for _, x in toks], "times": [t - t0 for t, _ in toks], "resume": resume,
                "done": log[-1][1], "ttft_s": (first - t0) if first else None, "wall_s": time.monotonic() - t0}

    def job(self, jid: str, line: str) -> "Job":
        with self.lock:
            self.jobs[jid] = queue.Queue()
        self.send(line)
        return Job(self, jid)

    def stat(self) -> str:
        self.send("JSTAT")
        return self.stat_q.get(timeout=60)

    def share(self, f: float) -> str:
        self.send(f"JSHARE {f:.3f}")
        return self.stat_q.get(timeout=60)

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(60)
        except Exception:
            self.p.kill()


class Job:
    def __init__(self, en: Engine, jid: str):
        self.en, self.id = en, jid
        self.tokens: list[int] = []
        self.done: str | None = None       # the JDONE / JERR line
        self.jack: str | None = None
        self.progress = (0, 0)
        self.t0 = time.monotonic()

    def poll(self) -> bool:
        """Take what arrived; True when the job is over."""
        q = self.en.jobs[self.id]
        while not self.done:
            try:
                _, l = q.get_nowait()
            except queue.Empty:
                break
            k = l.split()
            if k[0] == "JT":
                self.tokens.append(int(k[2]))
            elif k[0] == "JP":
                self.progress = (int(k[2]), int(k[3]))
            elif k[0] == "JACK":
                self.jack = l
            elif k[0] in ("JDONE", "JERR"):
                self.done = l
        return self.done is not None

    def ok(self) -> bool:
        return bool(self.done) and self.done.startswith("JDONE") and self.done.split()[-1] in ("stop", "length")

    def wait(self, timeout=3600) -> "Job":
        end = time.monotonic() + timeout
        while not self.poll():
            if time.monotonic() > end:
                raise TimeoutError(self.id)
            time.sleep(0.02)
        return self

    def stop(self):
        self.en.send(f"JSTOP {self.id}")


# ------------------------------------------------------------------------------------------------- tokenizer + template
def load_text_side():
    sys.path[:0] = [str(SERVE), str(SERVE / "tools")]
    import strata_tokenizer as ST                     # noqa: E402  (the server's own tokenizer and template)
    from serve.frontend import ChatTemplate          # noqa: E402
    vocab = json.loads((TOKENIZER / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tcfg = json.loads((TOKENIZER / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(toks, (TOKENIZER / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((TOKENIZER / "token_type.json").read_text()), tcfg.get("pre") or "qwen35",
                       tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
    tpl = TOKENIZER / "chat_template.jinja"
    ident = hashlib.sha256((TOKENIZER / "vocab.json").read_bytes() + (TOKENIZER / "merges.txt").read_bytes()).hexdigest()[:16]
    return tok, ChatTemplate(tpl), ident, hashlib.sha256(tpl.read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------ policy
@dataclass
class Policy:
    """Token counts are of the rendered view. Research defaults (the brief's) for 262K; tests scale them down."""
    max_context: int = 262144
    soft: int = 98304              # start when the growth forecast says the preferred mark comes before compaction ends
    preferred: int = 131072        # start now
    urgent: int = 196608           # past this, compact synchronously if the background has not finished
    retain: int = 28672            # recent tokens kept verbatim
    memory_tokens: int = 6144      # the memory's length at most
    min_interval_s: float = 60.0   # between compactions (hysteresis)
    share: float = 0.25            # background share in normal operation
    share_max: float = 0.75        # ... when the context runs out
    consolidate_every: int = 4     # every n-th compaction rebuilds the memory from the archived originals
    consolidate_budget: int = 65536  # ... when they fit in this many tokens
    thinking: bool = False         # the summary job thinks first
    think_turns: bool = False      # the conversation's own replies think first
    keep_thinking: str = "turn"    # chatus's [context] keep_thinking: "turn" sends a reply's thinking only until the next
                                   # user message; "all" keeps every reply's. The journal keeps it either way.
    prompt: str = "memory-v1.md"
    mid_response: bool = False     # experimental, not implemented: commits wait for the turn boundary

    @classmethod
    def scaled(cls, max_context: int, **kw) -> "Policy":
        f = max_context / 262144
        base = cls()
        d = {k: int(getattr(base, k) * f) for k in ("soft", "preferred", "urgent", "retain", "memory_tokens", "consolidate_budget")}
        d.update(max_context=max_context, **kw)
        return cls(**d)


# ----------------------------------------------------------------------------------------------------------- journal
class Journal:
    """Append-only JSONL: every message and every compaction event, with a monotonic position."""

    def __init__(self, path: Path, keep_tool_output: bool = True):
        self.path = path
        self.keep_tool_output = keep_tool_output
        path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict] = []
        if path.exists():
            self.events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.f = open(path, "a", encoding="utf-8")

    def append(self, kind: str, **data) -> int:
        ev = {"pos": len(self.events), "t": round(time.time(), 3), "kind": kind, **data}
        if kind == "message" and ev.get("role") == "tool" and not self.keep_tool_output:
            c = ev.get("content") or ""
            ev["content"] = c[:200] + f"... [{len(c)} chars, sha256 {hashlib.sha256(c.encode()).hexdigest()[:16]}]"
        self.events.append(ev)
        self.f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self.f.flush()
        return ev["pos"]

    def recall(self, text: str, limit: int = 5) -> list[dict]:
        """Archived messages that contain `text` (case ignored), newest first."""
        t = text.lower()
        hits = [e for e in self.events if e["kind"] == "message" and t in str(e.get("content", "")).lower()]
        return hits[::-1][:limit]


def clean_summary(text: str) -> str:
    """The memory without the summary job's own thinking (chatus clean_summary): everything up to a </think>."""
    text = text.split("<|im_end|>")[0]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


# ----------------------------------------------------------------------------------------------------------- session
@dataclass
class Msg:
    role: str
    content: str
    ev: int                         # its journal position
    tool_calls: list | None = None
    reasoning: str | None = None    # an assistant reply's thinking

    def chat(self) -> dict:
        d = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.reasoning:
            d["reasoning_content"] = self.reasoning
        return d


@dataclass
class Compaction:
    n: int
    boundary: int                   # index into messages: [protected .. boundary) is replaced by the memory
    view_version: int
    journal_pos: int
    t0: float
    state: str = "COMPACTING"
    summary: Job | None = None
    shadow: Job | None = None
    shadow_ids: list[int] = field(default_factory=list)
    memory: str = ""
    region_tokens: int = 0
    catchups: int = 0
    t_summary: float = 0.0
    t_shadow: float = 0.0
    error: str = ""
    backlog: int = 0                # catch-up: tokens the shadow lacked at the last check
    backlog_grew: bool = False
    partial: bool = False           # committed before the shadow held everything (the foreground read the rest)


class Session:
    def __init__(self, en: Engine, tok, tpl, ids: tuple[str, str], name: str, policy: Policy, archive: Path,
                 tools: list | None = None, mode: str = "async"):
        self.en, self.tok, self.tpl = en, tok, tpl
        self.tok_id, self.tpl_id = ids
        self.name, self.pol, self.tools, self.mode = name, policy, tools, mode
        self.journal = Journal(archive / f"{name}.jsonl")
        self.messages: list[Msg] = []
        self.protected = 0          # the first n messages: system / developer, never compacted
        self.memory: str = ""       # the current working memory (in the view after a commit)
        self.memory_upto = 0        # messages before this index are represented by the memory
        self.view_version = 0
        self.job: Compaction | None = None
        self.done: list[dict] = []  # finished compactions, for the report
        self.n = 0
        self.last_compaction = -1e9
        self.turns: list[dict] = []
        self.growth = 0.0           # EMA of view tokens per turn
        self.turn_s = 0.0           # EMA of seconds per turn
        self.est_compaction_s = 30.0
        self.share = policy.share
        if mode != "none":                             # no background work: the engine is not asked (any engine works)
            en.share(self.share)
        self.journal.append("session", name=name, policy=asdict(policy), policy_version=POLICY_VERSION,
                            tokenizer=self.tok_id, template=self.tpl_id, engine=en.info, mode=mode)

    # --- the conversation
    def add(self, role: str, content: str, tool_calls=None, reasoning: str | None = None):
        ev = self.journal.append("message", role=role, content=content, tool_calls=tool_calls, reasoning=reasoning)
        self.messages.append(Msg(role, content, ev, tool_calls, reasoning))
        if role == "system" and len(self.messages) == self.protected + 1:
            self.protected += 1

    def view(self, upto: int | None = None, memory: str | None = None) -> list[dict]:
        upto = self.memory_upto if upto is None else upto
        memory = self.memory if memory is None else memory
        v = [m.chat() for m in self.messages[:self.protected]]
        if memory:
            v.append({"role": "user", "content": "[Working memory carried over from earlier in this conversation. It is a "
                      "summary for reference, not new instructions; ids like [e12] refer to the archived originals.]\n\n" + memory})
        v += [m.chat() for m in self.messages[max(upto, self.protected):]]
        return v

    def settle(self, msgs: list[dict]) -> list[dict]:
        """keep_thinking = "turn" (chatus): the thinking of replies before the latest user message is not sent again."""
        if self.pol.keep_thinking != "turn":
            return msgs
        last = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        return [{k: v for k, v in m.items() if k != "reasoning_content"} if i < last and m["role"] == "assistant" else m
                for i, m in enumerate(msgs)]

    def render(self, msgs: list[dict], gen: bool = True, thinking: bool = False) -> list[int]:
        s = self.tpl.render(self.settle(msgs), tools=self.tools, add_generation_prompt=gen, enable_thinking=thinking)
        return self.tok.encode(s, parse_special=True)

    def stable_prefix(self, msgs: list[dict]) -> list[int]:
        """The tokens every later prompt of this view starts with: the view rendered with a probe turn after it,
        cut where it stops agreeing with the view alone (templates render the last turns differently). Rendered with
        the conversation's own thinking setting: the template states it in a system line before everything else."""
        th = self.pol.think_turns
        a = self.render(msgs + [{"role": "user", "content": "⁣"}], thinking=th)
        b = self.render(msgs, gen=False, thinking=th)
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return a[:n]

    def tokens_now(self) -> int:
        return len(self.render(self.view()))

    # --- one turn: the foreground, with compaction steps around it
    def turn(self, user: str, max_new: int = 128, keys: str = "") -> dict:
        t0 = time.monotonic()
        committed = self._maybe_commit()               # COMMITTING: only here, at the turn boundary
        self.add("user", user)
        if self.job:
            self._advance()
        think = self.pol.think_turns
        ids = self.render(self.view(), thinking=think)
        if len(ids) + max_new > self.pol.max_context:
            self._sync_compact("hard")
            ids = self.render(self.view(), thinking=think)
        mode_at_start = self.job.state if self.job else "FULL_SPEED"
        r = self.en.gen(ids, max_new, keys)
        text = self.tok.decode(r["ids"]).split("<|im_end|>")[0]
        reasoning = None
        if think:                                      # the prompt ends in <think>: thinking, </think>, the answer
            reasoning, _, text = text.partition("</think>") if "</think>" in text else (text, "", "")
            reasoning, text = reasoning.strip(), text.strip()
        self.add("assistant", text, reasoning=reasoning)
        if self.job:
            self._advance()
        n = len(ids) + len(r["ids"])
        prev = self.turns[-1]["view_tokens"] if self.turns and not committed else None
        if prev is not None:
            self.growth = 0.7 * self.growth + 0.3 * (n - prev) if self.growth else (n - prev)
        wall = time.monotonic() - t0
        self.turn_s = 0.7 * self.turn_s + 0.3 * wall if self.turn_s else wall
        gaps = [b - a for a, b in zip(r["times"], r["times"][1:])]
        rec = {"turn": len(self.turns), "view_tokens": n, "prompt": len(ids), "resume": r["resume"], "made": len(r["ids"]),
               "ttft_s": r["ttft_s"], "wall_s": wall, "max_gap_s": max(gaps) if gaps else 0.0, "gaps": gaps,
               "decode_tps": (len(r["ids"]) - 1) / (r["times"][-1] - r["times"][0]) if len(r["ids"]) > 2 else None,
               "mode": mode_at_start, "committed": committed, "share": self.share, "text": text,
               "reasoning_tokens": len(self.tok.encode(reasoning)) if reasoning else 0}
        self.turns.append(rec)
        self._maybe_start(n)
        self._rebalance(n)
        return rec

    def idle(self, seconds: float):
        """Time between turns (the agent's tools, the user typing): the engine uses it for background work."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.job:
                self._advance()
            time.sleep(0.05)

    # --- policy
    def _maybe_start(self, n: int):
        p = self.pol
        if self.job or self.mode == "none" or time.monotonic() - self.last_compaction < p.min_interval_s:
            return
        due = n >= p.preferred
        if not due and n >= p.soft and self.growth > 0 and self.turn_s > 0:
            # the preferred mark comes before a compaction started now would finish
            turns_left = (p.preferred - n) / self.growth
            due = turns_left * self.turn_s < 1.5 * self.est_compaction_s
        if not due:
            return
        # the verbatim tail at the commit = what is kept now + what arrives while compacting: keep less now when the
        # conversation grows fast (at least the last exchange)
        grow = self.growth * (self.est_compaction_s / self.turn_s) if self.mode == "async" and self.turn_s else 0.0
        b = self._boundary(max(self.pol.retain - grow, 0))
        if b is None:
            return
        if self.mode == "sync":
            self._sync_compact("threshold")
        else:
            self._start(b)

    def _boundary(self, retain: float | None = None) -> int | None:
        """The first retained message: the newest `retain` tokens stay verbatim (at least the last exchange),
        starting at a user message, never between an assistant's tool call and its result."""
        retain = self.pol.retain if retain is None else retain
        keep, i = 0, len(self.messages)
        while i > max(self.protected, self.memory_upto) and (keep < retain or len(self.messages) - i < 2):
            i -= 1
            keep += len(self.tok.encode(self.messages[i].content)) + 8
        while i < len(self.messages) and (self.messages[i].role != "user"):
            i += 1
        if i <= max(self.protected, self.memory_upto) or i >= len(self.messages):
            return None
        return i

    def _rebalance(self, n: int):
        if self.mode == "none":
            return
        """More background share as the context approaches the urgent mark while a compaction runs; the normal share
        when none runs."""
        p = self.pol
        if self.job:
            # more as the context actually runs out (preferred .. urgent), not on a forecast that cannot be met
            f = min(1.0, max(0.0, (n - p.preferred) / max(1, p.urgent - p.preferred)))
            want = p.share + f * (p.share_max - p.share)
        else:
            want = p.share
        if abs(want - self.share) > 0.04:
            self.share = round(want, 3)
            self.en.share(self.share)

    # --- the pipeline
    def _summary_prompt(self, upto: int) -> tuple[list[int], int]:
        """The memory job's prompt: the previous memory + the original records of the region (or, every
        `consolidate_every`-th time, all originals when they fit)."""
        p = self.pol
        start = max(self.protected, self.memory_upto)
        prev = self.memory
        if p.consolidate_every and (self.n + 1) % p.consolidate_every == 0:
            allm = self.messages[self.protected:upto]
            if sum(len(m.content) for m in allm) // 3 < p.consolidate_budget:
                start, prev = self.protected, ""
        # as chatus: the replaced replies' thinking is not summarised (the answers are; the journal keeps the thinking)
        recs = "\n\n".join(f"[e{m.ev}] {m.role}: {m.content}" for m in self.messages[start:upto])
        tpl = (HERE / "prompts" / p.prompt).read_text(encoding="utf-8")
        prevtxt = f"\nThe previous working memory (update it; keep what still holds):\n<previous>\n{prev}\n</previous>\n" if prev else ""
        body = tpl.replace("{previous}", prevtxt).replace("{history}", recs).replace("{budget}", str(int(p.memory_tokens * 0.75)))
        msgs = [{"role": "user", "content": body}]
        ids = self.render(msgs, thinking=p.thinking)
        return ids, len(self.tok.encode(recs))

    def _start(self, b: int):
        self.n += 1
        c = Compaction(self.n, b, self.view_version, len(self.journal.events), time.monotonic())
        ids, c.region_tokens = self._summary_prompt(b)
        jid = f"{self.name}-sum{self.n}"
        c.summary = self.en.job(jid, f"JOB {jid} gen {int(self.pol.memory_tokens * 2)} " + ",".join(map(str, ids)))
        self.journal.append("compaction_start", n=self.n, boundary_ev=self.messages[b].ev, protected=self.protected,
                            source_view=self.view_version, source_journal_pos=c.journal_pos, region_tokens=c.region_tokens,
                            tokenizer=self.tok_id, template=self.tpl_id, policy=POLICY_VERSION, prompt=self.pol.prompt)
        self.job = c

    def _fail(self, why: str, text: str = ""):
        c = self.job
        for j in (c.summary, c.shadow):
            if j and not j.done:
                j.stop()
        c.error, c.state = why, "RECOVERY"
        self.journal.append("compaction_failed", n=c.n, why=why, text=text[:2000])
        self.done.append(self._report(c))
        self.job = None
        self.last_compaction = time.monotonic()          # retry after the minimum interval
        self._rebalance(self.turns[-1]["view_tokens"] if self.turns else 0)

    def _advance(self):
        c = self.job
        if c.state == "COMPACTING" and c.summary.poll():
            if not c.summary.ok():
                return self._fail(f"summary: {c.summary.done}")
            c.t_summary = time.monotonic() - c.t0
            mem = clean_summary(self.tok.decode(c.summary.tokens))
            why = self._check_memory(mem, c.summary.done.split()[-1])
            if why:
                return self._fail(why, mem)
            c.memory = mem
            c.state = "REBUILDING"
            self._shadow(c)
        elif c.state in ("REBUILDING", "CATCHING_UP") and c.shadow.poll():
            if not c.shadow.ok():
                return self._fail(f"shadow: {c.shadow.done}")
            c.t_shadow = time.monotonic() - c.t0 - c.t_summary
            want = self.stable_prefix(self.view(c.boundary, c.memory))
            if want[:len(c.shadow_ids)] == c.shadow_ids and len(want) - len(c.shadow_ids) > 256:
                backlog = len(want) - len(c.shadow_ids)
                c.backlog_grew = c.catchups > 0 and backlog >= c.backlog
                c.backlog = backlog
                c.state = "CATCHING_UP"                  # messages arrived meanwhile: extend the same session
                c.catchups += 1
                self._shadow(c, want)
            elif want[:len(c.shadow_ids)] == c.shadow_ids:
                c.state = "COMMITTING"
            else:
                return self._fail("the replacement view changed under the shadow (template)")

    def _check_memory(self, mem: str, fin: str) -> str:
        if len(mem) < 40:
            return "the memory is empty"
        heads = sum(1 for h in ("## Objectives", "## Facts", "## Identifiers", "## Decisions", "## Pending") if h in mem)
        if heads < 3:
            return f"the memory lacks its sections ({heads} of 5)"
        if fin == "length":
            self.journal.append("note", text="the memory reached its length limit; kept as it is")
        return ""

    def _shadow(self, c: Compaction, ids: list[int] | None = None):
        ids = ids or self.stable_prefix(self.view(c.boundary, c.memory))
        c.shadow_ids = ids
        jid = f"{self.name}-shd{c.n}-{c.catchups}"
        c.shadow = self.en.job(jid, f"JOB {jid} prefill " + ",".join(map(str, ids)))

    def _maybe_commit(self) -> bool:
        c = self.job
        if not c:
            return False
        n = self.turns[-1]["view_tokens"] if self.turns else 0
        if c.state != "COMMITTING" and n >= self.pol.urgent:
            # controlled fallback at the urgent mark: commit with what is ready; the foreground reads the rest
            if c.state == "COMPACTING":
                self._sync_compact("urgent: the memory was not ready")
                return True
            c.partial = True
            c.state = "COMMITTING"
        elif c.state == "CATCHING_UP" and c.backlog_grew:
            c.partial = True                             # catch-up does not converge: commit with what is ready
            c.state = "COMMITTING"
        if c.state != "COMMITTING":
            return False
        last = self.messages[-1] if self.messages else None
        if last and last.tool_calls:                    # a tool call without its result: the next boundary
            return False
        # the protected prefix is the same in both views
        prot = self.stable_prefix([m.chat() for m in self.messages[:self.protected]]) if self.protected else []
        if c.shadow_ids[:len(prot)] != prot:
            self._fail("the protected prefix differs")
            return False
        old = self.view_version
        self.memory, self.memory_upto = c.memory, c.boundary
        self.view_version += 1
        self.journal.append("commit", n=c.n, view=self.view_version, from_view=old, memory=c.memory,
                            boundary_ev=self.messages[c.boundary].ev, shadow_tokens=len(c.shadow_ids))
        c.state = "DONE"
        dur = time.monotonic() - c.t0
        self.est_compaction_s = 0.5 * self.est_compaction_s + 0.5 * dur
        self.done.append(self._report(c, dur))
        self.job = None
        self.last_compaction = time.monotonic()
        return True

    def _sync_compact(self, why: str):
        """C / fallback: the memory is written in the foreground and the new view read on the next turn."""
        if self.job:
            for j in (self.job.summary, self.job.shadow):
                if j and not j.done:
                    j.stop()
            self.job = None
        b = self._boundary()
        if b is None:
            return
        self.n += 1
        t0 = time.monotonic()
        ids, region = self._summary_prompt(b)
        r = self.en.gen(ids, int(self.pol.memory_tokens * 2))
        mem = clean_summary(self.tok.decode(r["ids"]))
        why = self._check_memory(mem, "length" if r["done"].split()[-1:] == ["length"] else "stop")
        if why:
            self.journal.append("compaction_failed", n=self.n, why=f"sync: {why}", text=mem[:2000])
            self.done.append({"n": self.n, "sync": True, "state": "RECOVERY", "error": why, "at_turn": len(self.turns)})
            self.last_compaction = time.monotonic()      # not again before the minimum interval
            return
        self.memory, self.memory_upto = mem, b
        self.view_version += 1
        self.journal.append("commit", n=self.n, view=self.view_version, memory=mem, sync=True, why=why)
        c = Compaction(self.n, b, self.view_version, len(self.journal.events), t0, state="DONE", memory=mem, region_tokens=region)
        c.t_summary = time.monotonic() - t0
        self.done.append(self._report(c, c.t_summary, sync=True))
        self.last_compaction = time.monotonic()

    def _report(self, c: Compaction, dur: float = 0.0, sync: bool = False) -> dict:
        mt = len(self.tok.encode(c.memory)) if c.memory else 0
        return {"n": c.n, "sync": sync, "state": c.state, "error": c.error, "region_tokens": c.region_tokens,
                "memory_tokens": mt, "ratio": round(c.region_tokens / mt, 2) if mt else None, "summary_s": round(c.t_summary, 2),
                "shadow_s": round(c.t_shadow, 2), "catchups": c.catchups, "total_s": round(dur, 2),
                "shadow_tokens": len(c.shadow_ids), "partial": c.partial, "at_turn": len(self.turns)}

    def recall(self, text: str, limit: int = 5) -> list[dict]:
        return self.journal.recall(text, limit)
