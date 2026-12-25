# Seamless context compaction (SC): architecture revision for dual P5000

Branch `seamless` (from `p5k-speed`). Answers the "Mandatory architecture revision: dual-P5000 continuous inference and
asynchronous context compaction" brief: what of it the engine already had, what this branch adds, how it is tested,
and what remains. Pascal (sm_61) is the target throughout. The measurements were taken on the RTX 6000 pair with
`WM_TC=0`, which is the Pascal kernel path (the p5k-speed tensor-core prompt path is wrong on sm_75: see
`RTX6000_P5K_REGRESSION.md`). Absolute speeds on P5000 are lower; the ratios are what carry over.

## 1. What the engine already had (M0, audit)

| Brief | In the engine before this branch |
|---|---|
| model / session separation (§5) | `TpEngine` holds the weights, `TpState` everything mutable: per layer KV or GDN state, PLE ring, scratch, graphs, drafter cache, prompt scratch. Any number of states can exist over one engine. The kernel scratch shared by states (`g_dp` and friends) is the only shared mutable data: switching states needs a device sync, nothing else. |
| dual-GPU execution (§3, §4) | H2: every layer split over both cards (attention heads and experts halved), activations exchanged per layer. Weights stay resident and are never moved for a mode change. Measured and tuned upstream (STATUS.md); not revisited here. |
| dynamic KV, paging (§15) | C2 paged KV: host copy plus a device pool of `WM_KV_RESIDENT` positions; C8 promotion to resident when it fits; C10 demotion. Per-card budgets come from `cudaMemGetInfo` on each card, never from the sum. |
| prefix reuse, snapshots (§11) | `serve`: prefix reuse against the held tokens plus up to two prompt-end checkpoints (Q6F-I1). |
| speculative decoding (§13) | MTP drafter per state (its own cache); the verify window rolls back rejected rows. |

What it lacked: a second state that does useful work while the first one serves, a way to schedule the two, and a
policy that decides what to compact and when.

## 2. Pascal constraints and the choices they force

- **No useful kernel preemption, so background work is bounded by size, not priority.** A background slice is one prompt
  piece of `WM_BG_CHUNK` rows (128 by default; 512 when the foreground is idle) or one generated token. Slices run
  only between foreground decode steps and while the foreground is idle, never inside a foreground prompt read.
  CUDA stream priorities are not relied on (the engine creates none).
- **Two 16 GB cards with 13.74 GiB of weights each, so background state must be cheap on the device.** A background
  session keeps its KV paged to the host (`StateOpts::background`: host copy plus the small device pool) and is not
  promoted while in the background. Measured: about 280 MiB per card per session, including the drafter cache.
  Promotion to resident happens when the session is adopted, after the old foreground state has been released (the
  memory it frees is what the promotion uses).
- **No peer access or NVLink assumed.** Nothing here adds GPU-to-GPU traffic: a background session uses the same H2
  path as the foreground.
- **Prompt speed (about 1,100 tokens/s on P5000) sets the cost of a replacement context.** Rebuilding a 40K view costs
  about 36 s of prompt work on P5000. That is why it has to happen in the background, and why the policy keeps the
  verbatim tail small when the conversation grows fast (§5).
- **One drafter.** The drafter cache is per state (so an adopted session drafts at once), but background generation
  itself does not draft: it decodes token by token, which is cheap to slice.

## 3. Engine: background sessions (SC-1, SC-2)

`crates/wm-engine`: `StateOpts { kv: Auto|Resident|Paged, promote, mtp }` and `new_state_opts`; `trim` (drops
graphs, prompt scratch, verify-window scratch of an idle session); `free_mem` per card; `sync`; `adopt` (allow
promotion and promote when it fits). The prompt path's drafter steps now depend on the state having a drafter cache.

`crates/strata-wm/src/serve_bg.rs`, on the existing stdin/stdout protocol:

```
JOB <id> prefill [chunk=N] ids      a session holding exactly ids[..n-1]; extends the idle pool session with the
                                    longest exact prefix of ids (catch-up)
JOB <id> gen <max_new> [keys] ids   background generation (the memory); JT <id> <tok> per token
JSTOP <id>   JSTAT   JSHARE <f>     cancel; status (mode, sessions, free MiB per card); background share
JACK / JP / JDONE / JERR            accepted, progress, finished (stop|length|cancel), failed
```

Scheduling: while the foreground is idle, slices run back to back until a line arrives (so a new request waits for
at most one slice). While it decodes, slices run between steps as long as `bg_time <= share/(1-share) * fg_time`
and the slices of that gap took less than `WM_BG_GAP_MS` (40 ms by default).

Commit: a `GEN` whose prompt agrees with a pool session for at least `WM_BG_ADOPT_MIN` (64) tokens more than the
foreground can reuse adopts that session: it becomes the foreground, only the rest of the prompt is read, and the old
foreground state is released (`WM_BG_KEEP_OLD=1` keeps it in the pool). Only exact token prefixes are adopted.

Failures: a failed job drops its own session and reports `JERR`; the foreground is never touched. Fault injection:
`WM_BG_FAULT=create|slice|adopt`.

Modes (`JS mode=`): FULL_SPEED (no job), COMPACTING (a gen job), REBUILDING (a prefill job on a new session),
CATCHING_UP (a prefill job extending a session), RECOVERY (the last job failed). COMMITTING is the controller's
state: the engine's side of it is the adoption.

## 4. Engine results (bench/serve/bg_test.py, Qwen4-35B-A3B huihui Q6, both cards, greedy)

| Check | Result |
|---|---|
| background-built state, adopted | exactly the ids of a foreground state that holds the same tokens when built in one call. Built in 128- or 512-row slices it matches neither the cold run nor the same-split run: the numbers depend on how a prompt is divided into calls, as they already do for ordinary prefix reuse (a foreground resuming at 3,999 tokens differs from the cold run at token 13 as well). Not exact across partitions, by construction. |
| background generation | same 64 ids as the same prompt in the foreground |
| foreground during a 24K background read (share 0.25) | ids unchanged; decode 74% of alone (234 to 174 tokens/s with drafts); token gap p99 15 to 171 ms, max 197 ms (one 128-row slice) |
| catch-up | a job extending a held session reused 3,999 tokens; 300 more tokens took 242 ms |
| JSTOP | ends the job at its last slice; the foreground goes on |
| memory | about 280 MiB per card per background session; an adoption frees the old foreground state (about 1 GB per card at 4K) |
| faults (create, slice) | `JERR`, mode RECOVERY, the foreground's ids unchanged |

## 5. Controller: policy, journal, commit (SC-4, `tools/seamless/seamless.py`)

The policy lives outside the engine because it needs the conversation's structure (roles, tool calls, the chat
template), which the engine does not see. The controller uses the server's own tokenizer and template.

A `Session` is one logical conversation. The model sees a view of it:

1. protected prefix: the leading system messages (and tools), never summarised; checked at every commit;
2. working memory: a user-role message framed as data ("a summary for reference, not new instructions"), never a
   system message, so instructions quoted in old tool output are not promoted;
3. the recent messages, verbatim;
4. the current turn.

Every message and every compaction event goes to an append-only JSONL journal with a monotonic position. The memory
cites journal positions (`[e17]`); `recall(text)` searches the originals. `keep_tool_output=False` stores tool
output as a prefix plus a hash only.

Pipeline (async mode): the memory is generated as `JOB gen` from the previous memory plus the original records of
the region (every `consolidate_every`-th time from all originals, when they fit, so summaries are not summarised
forever). The memory is checked (non-empty, at least 3 of 5 key sections). Then the replacement view's stable token
prefix is read as `JOB prefill`. If messages arrived meanwhile, a catch-up `JOB prefill` extends the same session.
At the next turn boundary the session switches views, and the engine adopts the prepared session. Commits never
happen in the middle of a reply or while a tool call waits for its result. Failure at any step leaves the current
view as it was and retries after `min_interval_s`. When the hard limit is reached first, compaction runs
synchronously.

Triggering: at `preferred`, or from `soft` on when the growth forecast (an EMA of tokens and seconds per turn) says
the preferred mark comes before a compaction started now would finish. The boundary leaves `retain` minus the growth
expected during the compaction, so the verbatim tail at commit is about `retain`. Rebalancing: the background share
rises from `share` towards `share_max` only when the forecast says the compaction would not finish before the urgent
mark, and returns to `share` once it is committed.

The memory prompt is versioned (`prompts/memory-v1.md`): sections for objectives, instructions, preferences, exact
facts and numbers, identifiers, decisions with reasons, hypotheses and rejected ideas, pending actions, tool calls and
uncertainty; history inside `<history>` is declared data.

## 6. End-to-end results (bench/serve/seamless_e2e.py)

Same engine and model as §4, one process, a fresh session per mode, greedy, drafts on, thinking off (the thinking
workload is §6.3). The policy thresholds are scaled down so a run takes minutes. "Quiz" asks for six exact values
planted in the first turns. Raw data: `runs/sc/e2e3/report.json`.

### 6.1 Conversation (`chat`: 250-token turns, 200-token replies, 2 s pauses; soft/preferred/urgent 7K/9K/15K)

| | none | sync | async |
|---|---|---|---|
| wall time, 46 turns | 133.1 s | 181.3 s | 135.8 s |
| tokens per hour (replies) | 114,546 | 87,259 | 114,427 |
| quiz | 6/6 | 5/6 | 6/6 |
| longest turn | 1.09 s | 4.0 s (+ 7 to 11 s per compaction) | 1.31 s |
| decode while compacting (p50) | - | - (stopped) | 150 t/s = 72% of 209 |
| token gap p99 / max | 17 / 38 ms | 16 / 39 ms | 23 / 181 ms |
| first token on the commit turn | - | - | 0.47 and 0.39 s (normal 0.38 s) |
| adopted at commit | - | - | 4,351 of 4,630 and 5,323 of 5,350 prompt tokens |
| compression | - | 3.8x, 1.8x, 1.5x, then a failed update | 5.4x, 3.2x |

The brief's targets for this case are met: 70 to 85% of foreground decode during compaction (72%), handover within
one or two token intervals of a normal turn (+0.01 to 0.09 s on the first token), and no loss in the quiz.

### 6.2 Tool output at prompt speed (`tools`: a 1,500-token tool output a second; 14K/18K/30K)

| | none | sync | async |
|---|---|---|---|
| wall time, 46 turns | 73.9 s | 155.9 s | 132.7 s |
| quiz | 6/6 | 4/6 | 6/6 |
| longest turn | 1.4 s | 4.8 s (+ 11 to 19 s per compaction) | 26.4 s (two foreground fallbacks) |

Here the conversation grows at about 1,550 tokens a second, close to what both cards read at all
(about 1,200 tokens/s on this path). A background rebuild cannot catch up with that, whatever its share, and the
controller falls back at the urgent mark (§5): the memory is finished in the foreground and the next turn reads the
new view. The background work done until then is lost. An earlier policy that raised the share from the soft mark on
cut the foreground to 25% for 100 s and still did not finish; rebalancing now follows the context actually used.

Known weakness: an updated memory grows until its length cap (2,400 tokens here) and then loses its last
sections; repeated synchronous compaction lost two of six facts. Consolidation from the originals
(`consolidate_every`) is off in these runs.

### 6.3 Thinking (chatus's `keep_thinking`)

The replies think first (400-token budget, quiz 600); `think` drops the thinking of replies before the latest user
message, as chatus's `keep_thinking="turn"` does, and the memory job never sees it; `think-all` keeps all of it.
Measured on the RTX build (§6.4, `runs/rtx6/e2e/report.json`), 46 turns, thresholds 7K/9K/15K.

| | think, none | think-all, none | think, async | think-all, async |
|---|---|---|---|---|
| wall time | 142.8 s | 159.8 s | 156.6 s | 176.8 s |
| largest prompt | 16,284 | 24,287 | 10,438 | 12,801 |
| compactions | - | - | 2 | 3 |
| first token on the commit turns | - | - | 0.33, 0.34 s | 0.32, 0.32, 0.17 s |
| quiz | 6/6 | 6/6 | 6/6 | 6/6 |

Dropping old thinking keeps the context a third smaller and the run 11% shorter, with no loss in the quiz. Part of
the difference is that the model thought twice as long (9,279 against 4,244 tokens) when its earlier thinking stayed
in view. With compaction, it means one compaction fewer in 46 turns.

Bug found here: the chat template states the reasoning effort in a system line before everything else, so a shadow
rendered with thinking off shared 9 tokens with the next thinking prompt and was never adopted (every commit re-read
the view: 1.4 to 1.9 s). The shadow is now rendered with the conversation's thinking setting.

### 6.4 RTX 6000 (Turing) build: `seamless-rtx`

Branch `seamless-rtx` = production's rc3 (Turing prompt path, drafter split, pictures) + the SC commits. Build with
`WM_CUDA_ARCH=sm_61,sm_75` as production is: a build for sm_61 alone runs on these cards but computes garbage and
later faults (cuda error 700); that, not the engine, was behind the crashes first seen in the port. With the right
build the port's replies are identical to production's binary on five prompts, and every check of §4 passes.

Pictures stay a run-time option (`--vision`). A request with pictures never adopts a background session (those hold
text only) and reads its prompt the usual way; a retained tail with pictures is re-read by the foreground at commit;
pictures in the summarised part become text in the memory.

RTX-specific change: background KV is resident where it fits (`WM_BG_KV`, default `auto` here, `paged` on Pascal),
and between two foreground tokens a resident session reads through decode's 8-row windows (`WM_BG_WIN_ROWS`, 0 =
always prompt chunks). A prompt chunk costs about 80 ms before its first row (`WM_PF_TIME`: 32 rows 102 ms in all,
512 rows 181 ms); a window costs about 16 ms for 8 rows. While the foreground is idle, chunks of 512 are still used.

Engine, a 24K background read while the foreground decodes 400 tokens (`runs/rtx6`):

| background slice between tokens | foreground alone | with background | longest gap | background rows during decode |
|---|---|---|---|---|
| chunk 128 (as Pascal) | 254 t/s | 201 t/s (79%) | 145 ms | 512 |
| windows, 8 rows | 269 t/s | 202 t/s (75%) | 50 ms | 240 |
| windows, 16 rows | 254 t/s | 198 t/s (78%) | 66 ms | 256 |
| windows, 32 rows | 255 t/s | 198 t/s (78%) | 97 ms | 256 |
| Pascal path on the same cards (WM_TC=0), chunk 128 | 234 t/s | 174 t/s (74%) | 197 ms | - |

End to end (`runs/rtx6/e2e`, same workloads as §6), against the Pascal path on the same machine (`runs/sc/e2e3`):

| | Pascal path | RTX build |
|---|---|---|
| chat, none / async wall time | 133.1 / 135.8 s | 123.6 / 127.2 s |
| chat decode normal / while compacting | 209 / 150 t/s | 222 / 159 t/s (72%) |
| chat token gap while compacting, p99 / max | 23 / 181 ms | 33 / 54 ms |
| chat first token on commit turns (normal) | 0.47, 0.39 s (0.38) | 0.35, 0.29 s (0.24) |
| chat compression | 5.4x, 3.2x | 7.2x, 3.9x |
| tools, none / async wall time | 73.9 / 132.7 s | 61.1 / 105.8 s |
| tools longest turn (async) | 26.4 s | 21.5 s |
| quiz, all async runs | 6/6 | 6/6 |

Not solved on either: the `tools` workload grows faster (about 1,000 tokens a second here) than a memory can be
written beside it (15 to 18 s of generation), so both of its compactions fall back to the foreground at the urgent
mark. Starting earlier from the growth forecast, or writing the memory of a tool output while it is read, are the
next things to try.

### 6.5 Server integration (in production since 2026-12-16)

The compaction runs inside the production server, transparently for the client: `tools/seamless/server/` holds the
module (`seamless.py`, copied to `terminal/serve/`), its memory prompt and the server patch (`server-seamless.patch`,
`patch -p1` in `terminal/`, re-apply after a server update like `/v1/feed`).

- **Opt-in per request**: header `X-Strata-Seamless: 1` or `"strata_seamless": true`; `STRATA_SEAMLESS=all` for every
  request, `off` for none. Other clients (the guest's Qwen Code) see no change. chatus on the ikuri branch sends the
  header on chat and feed requests (`CHATUS_SEAMLESS=0` leaves it out; its own summary requests never carry it).
- **Session identity without ids**: the client keeps sending its whole conversation. A finished compaction is a record
  *hash of the original messages [0, k)* -> *protected system messages + a memory message*. A request whose messages
  start with exactly those originals (hashed: role, content, tool calls, tool ids; not the thinking, which chatus
  drops from older replies) is sent as the record plus its own messages from k on. Exact, never by similarity; a
  client that changes old messages (its own compaction) simply misses the record and is served as sent.
- **When**: after a request whose compacted prompt has `STRATA_SEAMLESS_START` tokens (40960), at most every
  `..._MIN_GAP_S` (90 s). The job starts when the engine is idle (or after `..._IDLE_WAIT_S`, 20 s): replies are not
  slowed by the memory job in normal use.
- **Steps**: `JOB gen` (the memory, thinking off, at most 1.5 x `..._MEMORY` tokens; the five section headings are
  checked) -> `JOB prefill` of the stable prefix of the compacted view, rendered by the server's own `encode_prompt`
  with the conversation's settings (so the next request's tokens start with it exactly) -> up to two catch-up
  prefills when messages arrived meanwhile -> the record is saved (`home/seamless/records.json`) and the next request
  switches: the engine adopts the prepared session (log: `-> adopt`).
- **Memories (UR5K-8, `crates/strata-api/src/memory.rs`; each off unless set, Rust server only)**: `STRATA_SEAMLESS_PROMPT_FILE` = `seamless_memory_v2.md` updates the previous memory instead of
  rewriting it; `..._MASK` (characters): longer tool results become one line in the summary prompt, but for errors and those of the newest `..._MASK_KEEP` (3) rounds; `..._PIN=1`: standing
  instructions a memory lost or reworded come back (one that cites a newer record counts as changed, `- WITHDRAWN` as cancelled); `..._CURATE_EVERY=N`: every Nth compaction, and over the budget
  (not twice in a row), the memory is tidied by a prompt of its own (`seamless_curate.md`, state `CURATING`); one that comes out incomplete is not used. Evaluation: `bench/serve/memory_chain.py`.
- **When a memory goes wrong (UR5K-9; on with `..._PIN` or `..._CURATE_EVERY`)**: the word budget follows the tokens a word really takes (1.5 x `STRATA_SEAMLESS_MEMORY` tokens); a previous memory a quarter over it is
  trimmed in every section but the standing instructions; a memory cut at the limit, or without a section, gets the missing entries from the one before (journal `carried`). A job that fails with the prompt over the
  urgent mark or a request waiting, or for the second time in a row, still compacts: the previous memory plus the newest removed records, shortened (journal `emergency`, `/v1/seamless` `emergencies`). A history far
  too long for the context that matches no record is matched by the last eight replies before a record's cut, so a client that shortened old tool results keeps its memory (record `reanchored`).
- **Failure**: any failed, stale (engine restart) or slow (`..._MAX_S`, 900 s) job is dropped; the conversation goes
  on uncompacted, and the client still holds every original. A memory without its sections is refused.
- **Long tasks** (in production on the 2x RTX 6000 box since 2026-12-16; not yet run on the P5000s):
  - a cut no longer needs a user message: without one in the recent part it falls before the assistant message
    whose tool calls it would split, and the user's last message stays verbatim after the memory;
  - a job whose conversation the client rewrote is cancelled (`JSTOP`); one silent for 300 s yields the slot;
  - the background share follows the fill (`JSHARE` 0.5 from 60 % of the context, 0.75 from 75 %);
  - from 85 % of the context, or when the prompt does not fit, the request waits for the memory (300 s at most,
    SSE comments meanwhile; `/health` says `"seamless_wait": true`, and chatus 0.5.61 then leaves compacting to the server).
  Tests without a GPU: `tools/seamless/server/test_jobs.py`; soak: `seamless_soak.py --task`.
  Soak on the RTX 6000 box, 144k context, 2 h (`seamless_soak.py --task --hours 2`, run seamless-task-soak-20261216):
  1122 of 1122 requests answered; after compactions the output path from the prompt 51/51 and a fact from a summarised
  tool result 51/51; largest prompt 106.6k; other clients 77/77; engine RSS flat at 49.5 GB. A single 126k request
  waited 71 s for its memory and was answered. A history too long for one summary prompt is summarised in passes
  (`/health`: `"seamless_oversize": true`; chatus 0.5.62 then sends such a conversation whole): a 179k request on the
  144k window was answered after 110 s in two passes, with the output path and codes planted at its start, middle and end.
- **Usage**: the server reports the compacted prompt's size, so chatus (which compacts at `compact_at_tokens`, 65536
  in ikuri's config, from the reported usage) does not compact on its own while this keeps up.
- `GET /v1/seamless`: mode, settings, counters, the running job's state. Journal: `home/seamless/journal.jsonl`.
- Live test through the API: `bench/serve/seamless_live.py`; soak: `bench/serve/seamless_soak.py`.

2-hour soak of production (2026-12-16, RTX 6000, `seamless-rtx` 331d05d, 147K context; one opted-in conversation
growing ~1.2K tokens per turn every 2-6 s, other clients every ~90 s, embeddings every 10 s): 562 of 562 turns, other
clients 75 of 75, embeddings 0 failures, no engine restart. 25 compactions committed (median 260 s, max 397 s with
the foreground nearly always busy), 20 switches adopted the prepared session (30-35K tokens held). Recall of planted
codes that were only in the memory: 25 of 25, 23 of them from 6+ compactions back. The conversation stayed at 53K-93K
tokens (one peak of 130K) at this growth rate, about 10x faster than speech. Memory: engine RSS rose 35 -> 49 GB in the
first 24 minutes (paged host copies) and stayed flat for 90 minutes; card memory swung 16.7-18.3 GB with no drift;
server 211 -> 247 MB. Slow first tokens (p95 26 s) were full re-reads: after another client's request (the engine
holds one foreground conversation) and around the test's every-7th thinking turn (the Qwen4 template states the
thinking setting at the top of the prompt, so switching it re-reads everything; chatus keeps one level). 2 compactions
failed with "every background session is busy": the next job started while an urgent switch's read was still running;
fixed (the module waits for every job it sent).

## 7. Revised plan (M0 to M2 and after)

- **M0 audit**: done for what compaction needs (§1). Peer access, PCIe and thermal characterisation stay upstream's
  (STATUS.md); nothing here changes clocks, power, fans or boot settings.
- **M1 reference**: the dual-card H2 engine as it is (p5k-speed). Every SC change is opt-in at run time: without
  `JOB` lines the server behaves exactly as before (no background session is created).
- **M2 sessions**: done as SC-1 (per-state options, adoption, per-card memory checks). Isolation is by construction
  (separate `TpState`), with a sync at every switch because of the shared kernel scratch.
- **Next**:
  1. Server integration: route `J*` lines in `terminal/serve/server.py` (or a socket of their own, so the request
     reader does not change), and an opt-in session id on chat requests so a client's full-history resend maps to
     the compacted view instead of undoing it.
  2. ikuri / chatus: chatus already writes incremental summaries; with the server side it can request the memory as a
     background job and have the next prompt prepared, instead of waiting for both.
  3. Pascal run on the P5000 machine (production uses the split-mode prompt path there; check `WM_BG_CHUNK` and
     `WM_BG_GAP_MS` against its slower prompt rate).
  4. Longer stability runs (the brief's 1 to 72 hours); repeated compaction cycles beyond the two measured here.
  5. Not started: commits in the middle of a reply, approximate KV grafting or positional rebasing (only exact
     rebuilds are used), several background sessions at once, CPU-side background work.
