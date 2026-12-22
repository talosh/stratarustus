# The server in Rust (plan, 2026-12-22)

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

## Where it stands (2026-12-22)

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
- Known gaps, in order of how much they block: the generation side of a forced call with thinking on; pictures (`GENI`); seamless;
  the engine protocol's newer lines (the crate speaks the 2026-12-10 `GEN` form: no `JOB`, no `RESUME`, no `PP` accounting); `/metrics`, `/props`;
  per-message caches.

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
- **G2, the answer side** (`bench/serve/rust_reply_check.py`, `bench/runs/rust-server/g2/reply-1.json`): the same scripted engine replies
  (thinking, tool calls with typed parameters, two calls, unknown function, multi-line parameters, stop strings, Unicode, a cut call) through the
  Python and the Rust server, JSON and stream: **41 / 44 equal** after porting the Python parser's newline rules (after `</think>` and a call, before a call),
  truncated calls (dropped, `finish_reason` length), `<think>` as plain text, and stop-string token counts. The first run was 18 / 44. Open: the
  Python server streams a call's arguments while the model writes them (Rust sends a call when it is complete); a stop string made of newlines is
  counted one token later by Python.
- **Scale of what is left, measured from the Python source:** `OutputParser` alone is 1,285 lines (tool-name aliases for namespaced and MCP tools,
  recovery of calls written in other forms, calls inside the reasoning, stray `</think>`, code-fence tracking, argument repair); `server.py` is 10.7K lines
  (reasoning budgets, structured output, logprobs and bias validation, the Responses and Messages APIs, MCP, pictures, the job machinery of seamless).
  The differential harnesses above are what makes porting these safe one piece at a time: each piece is added with its cases to the corpus.

## First steps (this branch, `rust-server`)

1. ~~G0~~, ~~G1 (text)~~: done.
2. Per-message render and token cache keyed by the message hash (design point 2); the corpus must stay equal.
3. Bring the engine protocol up to the current `--serve` line and drive the real engine from the Rust server on staging (G2).
