# The server in Rust (plan, 2026-12-22)

> **On this branch (`seamless`, the P5000 line).** The server's files are taken from `seamless-rtx`, where the work was done and where the ledger rows (T069-T088,
> `docs/rtx6000/EXPERIMENTS.md`) and the run data are. The RTX engine changes are deliberately not here. **The Rust server has not been run on a P5000 host.** What was
> checked: this engine prints the same line formats (`READY`, `INFO`, `PP`, `RESUME`, `DONE`, `LP`, `JDONE`), and the crate builds and passes its tests here. Before using it on the P5000s:
> 1. `tools/serve/run-rust.sh` and `cutover.sh` are written for the RTX host's launcher (`run.sh`, model paths, `--vram-reserve-mib`, `--layer-split auto`, no API key). The
>    P5000 production starts with `run-rc2.sh` and a JSON config: write the matching launch line from that config's `args` and `env`, and pass `STRATA_API_KEY`.
> 2. `strata-api` reads only the `vision` section of a config. Settings such as `sampling_thinking` (thinking at T 0.98 here) are not read: a request that names no temperature gets the model card's 1.0.
> 3. Run `rust_real_gate.py`, `rust_real_soak.py` and the real client against it, as in the gate table below.

Goal (owner): the HTTP server that fronts `strata-wm --serve` moves from Python (upstream `serve/server.py` + our patches +
`serve/seamless.py`) to Rust, with every optimisation that follows from owning the whole path. Accuracy first: the prompt token ids and the
replies must be what Python gives (AGENTS.md rules 1 and 2). Production stays the Python server until each gate below is passed.

## What the Python server costs (measured, not guessed)

- 2026-12-22, in use: a 75 MB request of 28k messages: parse 0.6 s, then at least two hash passes of 1.3 s each (T069). Fixed in Python
  for both lines by an incremental hash chain (next request 0.11 s) and the `strata_base` protocol (the client stops sending the old part).
- G0, the Python server end to end (CPU only, mock engine, `bench/serve/server_scale.py`, 66 MB / 28k messages, record applied, view 49K tokens):
  next turn **2.62 s** (production code), 0.85 s with the incremental hash chain, 0.08 s with `strata_base`. The 0.85 s that is left is
  JSON parse plus message normalisation; both are what a Rust server removes for clients that still send the whole history.
- Components measured on this host (X5690) at 600 KB / 800 messages, for scale: `prefix_hashes` 17 ms, Jinja chat-template render
  93 ms (+40 tools), tokenizer encode of 300 KB 0.13 s (a prefix cache already makes a growing prompt incremental).
  These grow linearly; at the 75 MB scale the render and the encode of a cold history are seconds too. `bench/serve/server_overhead.py`
  measures the whole server-side cost end to end (a request refused after preparation, so no engine time): run it before and after.
- Not measured yet: the per-token cost of the streaming path (`openai_chunks`: UTF-8 assembly, stop strings, reasoning and tool-call
  parsing per token, SSE writes), thread hand-offs between the HTTP handler, the engine reader thread and the seamless worker.

## What exists

`crates/strata-api` (branch `production-rust-api`, 2026-12-10, 2.5K lines, brought here): hyper/tokio listener, auth, `/health`,
`/v1/models`, `/v1/chat/completions` (JSON and SSE, reasoning deltas, function calls, usage, stop strings, logprobs, logit bias),
a Qwen4 BPE tokenizer and a hand-written Qwen4 chat template (text only), an engine child manager (restart with backoff, cancel by
STOP, one request at a time), mock-engine HTTP tests, and an oracle script comparing prompts and ids with the pinned Python.
It predates: pictures, seamless (the `JOB` lines, checkpoints, `strata_base`), the sampling and thinking config, the reasoning
budget, `X-Strata-*` headers, `/metrics`, `/props`, the embedding service, MCP and the web UI. The engine protocol has grown since
(`GENI`, `JOB ...`, `JS`, `JP`, `JT`, `JDONE`, `RESUME`, `PP`, logit bias, thinking budget).

## What clients use (inventory of the repos here)

chatus, ikuri and friends call `/v1/chat/completions` (stream and not; tools, `tool_choice`, `reasoning_effort`,
`reasoning_budget*`, `chat_template_kwargs`, `stream_options`, `seed`, images), `/v1/models`, `/health`, `/metrics`, `/props`, the
seamless headers `X-Strata-Seamless` / `X-Strata-Keep-Thoughts` and (soon) `strata_base`, and the embedding service on its own
port. Nobody here calls `/v1/messages` or `/v1/responses`. The web UI and MCP are not used by production clients: out of scope until the owner says otherwise.

## Design

1. **Two processes first, one later.** Phase A keeps `strata-wm --serve` as the child (the protocol is the tested seam; a crash of the
   server does not take the GPU state with it). Phase B links the engine into the server binary (`wm-engine` is a library): no pipe,
   no text protocol, token ids handed over as `Vec<u32>`, the sampler's top-k and logprobs without formatting. B is where the
   remaining latency goes; it is only worth it once A is at parity.
2. **Prepare once, incrementally.** The server owns the conversation state: per conversation the rendered text of each message, its
   token ids and its hash, keyed by the message's content hash. A next request renders and tokenizes only the new messages (the
   template is deterministic per message given its neighbours' roles; the places where it is not — the generation prompt, the
   last-assistant thinking rule, tool blocks — are re-rendered from the last stable boundary). Same ids as a full render: gate 2.
3. **Seamless inside.** The compaction module (864 lines Python) is the largest piece of logic; it moves with its tests
   (`test_jobs.py` becomes the spec: 71 cases) and keeps the `strata_base` protocol. Its worker is a task, not a thread; the job
   lines are typed messages, not string prefixes.
4. **One request path, typed.** A request becomes `Prepared { ids, spans (pictures), sampling, budget, stops }` before the engine
   is touched; the stream path is a state machine over token ids (UTF-8, stop strings, think-tag and tool-call parsing) that
   allocates nothing per token.
5. **Westmere only.** `-C target-cpu=westmere`, `serde_json` without SIMD features (the first Axum build linked AVX2 memchr; see
   `docs/mvp/RUST_API.md`), `tools/check_isa.sh` on every binary.

## Gates (each one is a commit with data under `bench/runs/`)

| Gate | Done when |
|---|---|
| G0 measure | `server_overhead.py` and a per-token stream profile on the Python server, at 20K / 60K / 100K prompt tokens and at the 28k-message scale; written into `docs/RUST_SERVER.md` |
| G1 oracle | a recorded corpus (the soak and chatus tool loops against staging, with a tee on the engine's stdin): for every request the Python `GEN` line (ids, sampling, budget). The Rust server's prepared ids must be identical for all of them |
| G2 chat | `/v1/chat/completions` text, tools, reasoning budget, stop strings, `stream_options`, seed; same replies at temperature 0 as Python on the corpus; HTTP-level tests from the Python suite ported |
| G3 pictures | `GENI` path, picture keys, the elastic reader |
| G4 seamless | `test_jobs.py` ported; the staging soak (`seamless_soak.py`) passes with the same recall and failure counts as Python; `strata_base` |
| G5 operations | `/health`, `/metrics`, `/props`, `/v1/models`, auth, graceful stop, restart of the child, the llama-ctl / launch wrappers' probes |
| G6 A/B | interleaved Python / Rust runs of the chatus tool loop at 20K-140K context: time to first token, tokens per second, CPU use of the server; a month-end style soak of 2 h |
| G7 engine in process (optional) | only if G6 shows the pipe and the formatting still cost measurable time |

## Where it stands (2026-12-23)

Every gate below was run on this host against the Python server production runs (`/nvme/stratarustus-prod`, the code as deployed), with the data under
`bench/runs/rust-server/`. Order: the same requests to both, compared as a client sees them; then the real engine; then the real client.

| Gate | What | Result | Data |
|---|---|---|---|
| G1 prompt and GEN line | 119 request shapes (tool loops to 91,827 tokens, Unicode, special tokens, bad fields), the Python server's GEN line against the Rust one | **119 / 119 equal**, including the sampling defaults and the fit-to-context rules | `g1/corpus-7.json` |
| G2 answer side | scripted engine replies through both servers, JSON and stream: 44 cases, 3,644 parser-corpus replies, 48 multi-pass cases (thinking budget, forced calls, wrap-up) | **all equal** | `g2/`, `g2b/` |
| G2c what chatus reads | `return_progress`, `timings`, usage placement, `strata_checkpoint:false`, `/props` (template byte for byte), `/v1/models`, `/health`, 404s, the `max_tokens` shapes (strings, floats, bools, both fields), context fit (room 5000 / 1500 / 900 / 3 / -50), `/metrics` (keys, counts, last request) and the Prometheus names | **50 / 50 equal** | `g2c/chatus-4.json` |
| G3 pictures | png / jpeg / webp / EXIF-turned / two pictures / tool-result pictures / bad pictures, on the real engine | **17 / 18 equal**; the 18th differs by a Python object address in a note | `g3/pictures-1/` |
| G4 seamless | the job machine against the T069 Python module on a job mock (66 / 66 equal); two 25-minute soaks on the real engine, and the same soak on the Python server | Rust 161 / 161 turns, recall 8 / 8, side conversation 11 / 11, 8 compactions (final build, with pictures, `real-3`: 143 / 143, 7 / 7, 12 / 12, 7 compactions, server RSS 68 -> 83 MB against Python's 214 -> 220 MB; agent mode with thinking on, `real-4-task`: 151 / 151, task recall 11 / 11, 11 compactions, none failed; the same on the final binary, `real-6-task`: 206 / 206, 16 / 16, 15 compactions, none failed; 90 minutes with pictures, `real-5-long`: 433 / 433, recall 17 / 17, side 42 / 42, no engine restart, 15 of 17 compactions fail on the dense docs filler as the Python server's do, 3 of 130 in production's real traffic); Python 142 / 142, 6 / 6, 12 / 12, 6 compactions. **Both servers fail the same compactions** ("the memory lacks its sections", 2 of 8 and 3 of 6: the model's memory is cut short at about 13-14K characters with this filler) | `g4/real-2`, `g4/real-py-1` |
| G5 resilience | the engine killed mid-stream and idle, the picture reader killed, a client leaving a stream, SIGTERM; Rust and Python | both: the stream ends with an error event and `[DONE]` within 1 s, the next request is answered, a killed reader is started again, a client that leaves costs the next request 0.08 s. **Rust restarts the engine at once** (health is 503 for 30 s, then 200) where Python does it at the next request (40 s for that request). SIGTERM: exit 0 in 1.4 s, engine and reader gone, GPUs free | `g5/res-2`, `g5/res-py-1`; several clients (a waiting request that hangs up, six at once): identical answers, order and `/metrics` queue on both servers, `g5/queue-1` |
| G6 speed | (a) warm follow-up turns on the real engine, interleaved; (b) the 66 MB / 28,000-message chat on the mock engine, interleaved | (a) server share of the first-token wait on follow-up turns (Rust vs Python): 8K 2.6 vs 5.8 ms, 32K 5.6 vs 16.1, 64K 9.5 vs 30.8, **100K 13.4 vs 69.6 ms** (first token at 100K: 85 vs 140 ms); decode and cold turns equal. (b) next turn **0.46 s vs 2.62 s** whole history, **0.04 s** as a tail with `strata_base` (Python with the T069 fix: 0.08 s); first sight of the history 1.2 vs 3.8 s | `g6/ab-3`, `g6/scale-4` | Final binary (T084/T085, `g6/ab-4`): warm first token 8K 88 vs 91 ms, 32K 74 vs 84, 64K 81 vs 101, 100K 86 vs 141 (server share 2.7, 5.5, 9.5, 13.6 vs 5.7, 15.8, 30.9, 69.9 ms); the 66 MB chat's warm turn 0.32 s (0.43 s before the multi-threaded body reader, Python 2.62 s).
| G7 the real client | chatus's own live tests on the production launch script (`run-rust.sh 144k`, :8080, vision, seamless, embeddings), ABBA with the Python server | `live_strata_stage_preempt_and_activate` passes on both with the same figures (first segment reused 14,629 of 16,085, disconnect to idle 29 ms, finish=disconnect); `bench_context` 10 / 10 facts, 70-80K-token conversation, identical prompt and reused counts; warm turns first token **1.03-1.07 s Rust vs 1.11-1.14 s Python**, final recall 0.27 vs 0.33-0.75 s, cold turn 18.6-18.8 vs 18.8-19.2 s | `g7/rehearsal-3` |
| G8 fuzz | 5,500 random chat requests (odd roles and contents, tools, sampling fields of every JSON type, effort words, template kwargs, stop, logprobs, logit_bias, token limits) posted to both servers on a mock engine: status, 400 text, engine line | **2,500 / 2,500 and 3,000 / 3,000 equal** (before the fixes 1,251 / 2,500); also with every body forced through the multi-threaded reader | `bench/serve/rust_fuzz_http.py`, ledger T083 |

What changed on 2026-12-23 in the code, found by those gates: the incremental prompt encoder (Python's `PromptEncoder`); Python's context-fit rules (8-token
slack, the 1,024-token answer floor, the 400 text a client compacts on) and its `token_limit` validation; a normalisation that reads the request where it
is (no copy of the 66 MB parsed body, one copy per string, several threads from 256 messages, the parsed body freed off the request path: 0.65 s to 0.46 s
per turn); `/metrics` (JSON for the Monitor and chatus's live tests, Prometheus with vLLM's and llama.cpp's names); `STRATA_API_TIMING=1` (one stderr line
per stage); `STRATA_API_ENGINE_LOG` (the engine's stderr to a file, as the Python server's `log`).

### Cutover (an owner decision: it changes the service)

Nothing is installed. To run the Rust server in production, and to go back:

1. `cargo build --release` in `crates/strata-api` (`RUSTFLAGS="-C target-cpu=westmere"`); copy `target/release/strata-api` to `$P/bin/strata-api`
   and `tools/serve/run-rust.sh` to `$P/bin/run-rust.sh` (`$P` = `/nvme/stratarustus-prod`).
2. `tools/serve/cutover.sh install` adds one line to `$P/bin/run.sh` (a copy is kept as `run.sh.python`): when the file `$P/use-rust` exists, `run.sh`
   executes `run-rust.sh` with the same argument, so the unit, `llama-ctl` and the profile names stay as they are.
3. `touch $P/use-rust; llama-ctl use 144k q6` starts the Rust server. Check `llama-ctl status` (it reads `"api_key":false` from `/health`, which the
   Rust server writes), `curl :8080/props`, one chat turn and one picture.
4. Back: `rm $P/use-rust; llama-ctl use 144k q6`. The seamless directory (`home/seamless`: `records.json`, `journal.jsonl`) is shared and in the same
   formats, so a conversation's compactions carry over in both directions.

Not in the Rust server (the Python server has them; nothing on this host calls them, see the inventory): the tool-markup retry (did not fire once in
the production log of Dec 15-23), `/v1/messages`, `/v1/responses`, `/completion`, `/slots`, `/v1/status`, `/v1/feed`, `/v1/vram`, `/v1/telemetry`,
`response_format`, MCP, the web UI routes, hardware telemetry in `/metrics`, the read-ahead after a reply (`STRATA_SEAMLESS_PREWARM`, off in production).
Requests that use a field Rust does not act on are refused with a 400 that names it.

### Earlier notes (2026-12-22)

- **G0 done** (above). **G1 done for text**: `bench/serve/rust_corpus_check.py` posts 67 request shapes (effort words, template kwargs,
  history reasoning, tool loops with string / object / nested / unicode arguments, tool results as parts, `tool_choice` in OpenAI and
  Anthropic shapes, special tokens inside text, CJK / emoji / combining marks, a 91,827-token and a 31,671-token tool loop) to the real Python
  server (production code, mock engine, `bench/serve/mock_server.sh`) and compares the GEN line's token ids with `strata-api --prepare`:
  **67 / 67 equal**, and the requests Python refuses are refused (`bench/runs/rust-server/g1/corpus-3.json`).
- What the comparison found in the 2026-12-10 crate, now fixed: the loader refused the production pack (it says `pre: qwen35` + `ignore_merges`
  and 248,077 tokens, not `qwen4` / 248,320); `preserve_thinking=false` changed the prompt (the Python server ignores that kwarg, so the
  reasoning of earlier turns is always kept: parity wins, noted in `chat::prepare`); `tool_choice` with an unknown shape or name was a 400 (Python:
  acts as "auto"), and `required` / a named function with thinking on was refused (Python allows it and opens the call after the thinking:
  the Rust `complete` still refuses this, TODO for G2).
- Preparation time, same requests (`corpus-3.json`; Python's figure is the whole HTTP request incl. the mock engine, so it is an upper bound):
  91,827-token tool loop Rust 116 ms against Python 210 ms; 31,671 tokens 40 ms against 78 ms; small requests under 1 ms. A cold encode is
  1.3 us/token in Rust; the bigger saving is not parsing and not re-rendering what did not change (design point 2), which is still to do.
- Known gaps: see the feature inventory below.

- **Normalisation and hash chain in Rust** (`crates/strata-api/src/normalize.rs`; `bench/serve/rust_chain_check.py`): the server's message
  normalisation (parts, refusals, images, tool-argument repair incl. cut / single-quoted / non-JSON text, tool-result reordering, late
  system to user), Python's canonical JSON (float repr, escapes, sorted keys), a portable SHA-256 and the per-conversation chain cache.
  **110 / 110 requests equal to Python** (normalised messages and the whole chain; 42 of them are edge cases that only touch this layer),
  and the final hash of the 28,000-message history is identical (`4dd54ca6e87a`). Known gaps: NaN / Infinity in tool arguments, integers
  past 64 bits, lone UTF-16 surrogates.
- **Cost at 66 MB / 28k messages, this host** (`bench/runs/rust-server/g4/scale-bench-chain.txt`, same body as the Python numbers above):

  | | Python (server code, fixed) | Rust |
  |---|---|---|
  | JSON parse | 0.35 s | 0.16 s |
  | normalise | 0.21 s | 0.15 s |
  | chain, first sight | 0.94 s | 0.62 s |
  | chain, next turn (cache) | ~0.1 s | 0.075 s |
  | **next turn, whole history** | 0.85 s measured end to end | **0.39 s** |
  | next turn as a tail (`strata_base`) | 0.08 s | not measured (nothing to parse) |

  The remaining Rust cost is parse and normalise copying the whole history; a request that carries `strata_base` skips both.

- **Request path on the normalised messages** (`chat::parse` / `handle`): the body is parsed once, normalised, run through the seamless view
  (`X-Strata-Seamless`, `strata_base`, 409 `strata_base_unknown`, the response header) and rendered from the view. The 2 MB body limit is 1 GB, the request is
  permissive like the Python one (unknown fields ignored), and the fields the Python server acts on that Rust does not do yet are refused
  with a 400 naming them (`UNSUPPORTED` in `chat.rs`). Prompt ids **and the whole GEN line** (output limit, sampling defaults by thinking
  mode, penalties) equal Python's on **119 / 119** request shapes (`bench/runs/rust-server/g1/corpus-5.json`), tool order stabilisation included.
  `smoke::chat_with_seamless_...` is an HTTP test (mock engine): whole history and tail give the engine the same prompt.
- **The output parser** (`crates/strata-api/src/toolparse.rs`, a literal port of the Python `OutputParser` and its call-body functions, with a
  small backtracking regex engine in `mini_re.rs` that has Python's semantics: no AVX-using regex crate is needed). Its oracle is the Python
  parser itself: `bench/serve/parser_oracle.py dump` runs production's real `OutputParser` over its own parser corpus (`test_tool_corpus.py`,
  the golden file) and seeded mutations of it (truncation, duplicated and dropped characters, a second call, Unicode and code-fence noise,
  random thinking mode and finish reason), `strata-api --parse` runs the same text through the Rust port, and `compare` checks answer text,
  reasoning text, calls (name and arguments), the unread count and the repair notes. **Equal on every specimen: 1,281 (the corpus), 18,422 mutants
  whole, 3,721 and 43,005 in the server's `stream_tools` mode with the text fed 1, 3, 4, 5, 7 and 9 characters at a time, and the announced
  call's streamed argument text of a call that was cut.** The old Rust parser was equal on 391 of the first 1,281. Not ported: the compaction
  of the scanned body (memory only). Rust-only additions: none; where Rust differs from Python it is a bug of the port.
- **G2, the answer side through HTTP** (`bench/serve/rust_reply_check.py`; `bench/runs/rust-server/g2/reply-2.json` and `reply-corpus-1.json`): the
  same scripted engine replies through the Python and the Rust server, JSON and stream, compared as a client sees them (content, reasoning, calls,
  `finish_reason`, usage). The 44 hand-written cases are **44 / 44 equal** (the first run was 18 / 44), and 3,644 more comparisons
  (1,822 parser-corpus specimens, four seeds, each as JSON and as stream) are **all equal**. What was ported to get there: streamed tool-call arguments
  (`tool_start` / `tool_args`, as the Python server sends them), the stop-string matcher (cut at the first stop string, a held tail, no match across a
  call), Python's finish rule (`stop` only when a stop token was read, `tool_calls` only when every announced call finished), the
  non-streaming reply being built from the stream's chunks (`openai_collect`: a call the output ended inside is dropped unless the turn is
  `tool_calls`; reasoning equal to the answer is not sent twice), `reasoning_tokens` counted by parser state, and the rule that a tool the
  conversation called earlier counts as declared (`with_history_tools`). The Python server's markup retry is off in the corpus runs
  (`STRATA_TOOL_MARKUP_RETRY=0`), because it sends a second request to the engine that a script cannot answer; it is not ported.
- **G4, the seamless compaction jobs** (`crates/strata-api/src/jobs.rs`, `engine.rs` side channel; `bench/serve/rust_seam_jobs_check.py`,
  `bench/runs/rust-server/g4/jobs.json`): a port of the job half of T069 `seamless.py` (planning in `observe`, the worker that ticks every 200 ms,
  the summary prompts in passes, the points-back rewrite, `_stable_ids` probes, catch-up, the urgent switch, `JSHARE` pacing, the wait of a request
  for its conversation's job with early-opened SSE, `/v1/seamless`, the journal and records files in the same formats). The engine client got a
  side channel: `JOB` / `JSTOP` / `JSHARE` / `JSTAT` lines are written between and during replies, and `JACK` / `JP` / `JT` / `JDONE` / `JERR` / `JS`
  lines are read at any time, with a counter of engine processes so a job knows its engine restarted. The check runs the T069 Python server and the
  Rust server on one engine mock that speaks the job lines (`bench/serve/mock_jobs_engine.py`), the same conversations in the same order, and
  compares after every step: every line sent to the engine (JOB lines with their token ids; GEN lines by output limit and prompt ids), the
  `X-Strata-Seamless` header, the wait comments of a stream, `records.json`, the journal, `/v1/seamless`. **66 / 66 equal**: two compactions in a row
  (the second carries the first memory), a `strata_base` request against the first, a memory without its sections (job fails, planned again), a
  memory that points back (written again), and waiting requests as JSON and as stream (4.4 s each; early header `on; job=waiting`).
  Differences on purpose: the read-ahead after a reply (`STRATA_SEAMLESS_PREWARM`) is not ported; the job lines are handled at the tick. Needs
  the real engine next (G3-style soak with the job lines) before it counts.
- **Scale of what is left, measured from the Python source:** `server.py` is 10.7K lines. Besides the parts above, what a request can still reach
  and Rust does not do: see the inventory below.

## Feature inventory (Rust against the Python server, 2026-12-23)

| Area | State |
|---|---|
| `/v1/chat/completions`, text, thinking, stop strings, `stream_options`, usage, logprobs | done, equal on the corpus |
| what chatus reads: `return_progress` (`prompt_progress` chunks), `timings`, usage placement, `strata_checkpoint:false`, `/props`, `/v1/models`, `/health` | done, **50 / 50 equal** (`rust_chatus_check.py`, G2c), and chatus's own live tests pass (G7) |
| tools: typed parameters, recovery forms, aliases, calls in the reasoning, streamed arguments, history tools | done, equal on the corpus |
| reasoning budget (+ aliases), answer room, wrap-up, forced `tool_choice` after the thinking, repeated-token stop | done, **48 / 48 equal** (`rust_passes_check.py`, G2b) |
| request queue (one turn at a time, keep-alive comments, a gone client never takes the turn) | done |
| prompt, sampling and the GEN line | done, equal on 119 request shapes, and on 5,500 random requests over HTTP (status, 400 message, engine line: `rust_fuzz_http.py`, T083) |
| seamless: request side (`strata_base`, view, header, hash chain with cache) | done |
| seamless: the compaction jobs (`JOB` lines, summary, rebuild, journal, pacing, wait, `/v1/seamless`) | done, equal to Python on the job mock (66 / 66); two real-engine soaks of 25 min (below) |
| pictures (`image_url` data / file / http(s), `GENI`, picture keys, the resident reader, tool pictures left out when unreadable) | done, **17 / 18 equal** on the real engine (`rust_real_gate.py --pictures`; the 18th differs only by a Python object address in a note) |
| keyless start (`STRATA_API_KEY` unset), as the Python server | done |
| the tool-markup retry (`ToolMarkupHold`: the reply's end written again once when it ends in markup that is no call) | **not done**; it did not fire once in the production log of Dec 15-23 |
| loop recovery, the reasoning-close retry, non-finite-logits retry | not done (off in production / never seen in the log) |
| `/v1/responses`, `/v1/messages` (+ `count_tokens`), `/completion` | not done; no client on this host calls them (chatus, ikuri and dzambala use `/v1/chat/completions`) |
| `/metrics` (JSON, `?requests=all`, Prometheus by `Accept: text/plain` or `?format=prometheus`), `/metrics/prometheus` | done: keys, counts and the Prometheus names equal to Python's; the hardware telemetry, the conversation-cache view and batch slots are not there |
| `/slots`, `/v1/status`, `/v1/feed`, `/v1/vram`, `/v1/telemetry` | not done (`/health`, `/props`, `/v1/models`, `/metrics` done) |
| context fit (`fit_max_tokens`: 8-token slack, 1,024-token answer floor, the 400 text) and `token_limit` validation | done, equal on 13 `max_tokens` shapes and 5 context rooms |
| resilience: engine killed (stream and idle), reader killed, client leaves, SIGTERM | done, G5 |
| embeddings proxy (the engine serves its own listener), MCP, structured output (`response_format`), `/v1/images/generations`, the web UI routes | not done |
| the engine protocol's newer lines (`JOB` etc. and `RESUME` / `PP` / `DONE` timing done) | done |

## First steps (this branch, `rust-server`)

1. ~~G0~~, ~~G1 (text)~~: done.
2. Per-message render and token cache keyed by the message hash (design point 2); the corpus must stay equal.
3. Drive the real engine from the Rust server (`bench/serve/rust_real_gate.py`; gate 1 found the differences now fixed, a second run is due).
4. ~~The seamless job machine~~ (mock-equal); a real-engine soak of it (`bench/serve/seamless_soak.py` against the Rust server), then pictures.
