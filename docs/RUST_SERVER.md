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

## First steps (this branch, `rust-server`)

1. G0: run `server_overhead.py` and write the table here (needs the staging server; GPU is free of production only during tests).
2. G1: the tee wrapper and the corpus.
3. Bring `crates/strata-api` up to the current line: build it (standalone workspace), port its tests, add the oracle comparison for ids.
