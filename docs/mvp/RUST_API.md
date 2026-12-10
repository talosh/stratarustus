# Native Rust API for production

Branch `production-rust-api` starts from `5ffa269`. The Python A2 path on `mvp-api` is the compatibility baseline. The Rust frontend is a separate binary, `strata-api`, that owns one `strata-wm --serve` child. Both frontends can use the same engine protocol.

## Pinned Python server

Audit source is Strata v0.2.29, commit `3f72fa282604d2405e00a73c928c5076bc0c0df0` from `UPSTREAM.lock`.

| Area | Pinned source | Implication for the Rust port |
| --- | --- | --- |
| Lifecycle and engine protocol | `terminal/serve/server.py`, `StrataEngine`, and `crates/strata-wm/src/serve.rs` in this repository | Use READY's actual context. Keep one request active, drain cancellation before the next GEN, and preserve the child's prefix state. |
| Discovery and operations | `server.py:7944` (`do_GET`) and `:8362` (`do_POST`) | Support health and model discovery first. Existing launch and training wrappers probe `/health`. Inventory client use of status, metrics, slots, telemetry, load/unload and VRAM routes before cutover. |
| Prompt preparation | `server.py:5942` and `:5969`, `terminal/serve/qwen4_dialect.py`, `terminal/tools/strata_tokenizer.py` and the Q6 pack's `chat_template.jinja` | Match the actual Qwen4 pre-tokenizer, including its whole-piece lookup and special-token handling. Verify rendered prompts and token IDs for Unicode, literal control markers, thinking effort and tool history. |
| Generation semantics | `terminal/serve/server_parts/core.py`, `openai_api.py`, `anthropic_api.py` and `terminal/serve/responses.py` | Keep incremental UTF-8, stop strings, reasoning and tool-call parsing shared across API dialects. Verify sampling defaults, usage, finish reasons and error shapes independently of GPU performance. |
| Admission and security | `server.py:4620` (key settings), `:7860` (CORS) and `:8371` (POST routing) | Check which single-key and per-key policies are in use. Test the production client's authentication, queueing and disconnect behavior. |

The handler also serves a web UI, MCP and optional image endpoints. Client inventory determines whether any of those belong in the production cutover.

## Rust references

- **mistral.rs** is the closest reference for Axum routes, OpenAI chunks, SSE keep-alives, usage and reasoning/tool deltas. Its endpoint contracts differ in places, so use the pinned Python server as the comparison oracle. [HTTP API](https://docs.mistralrs.dev/reference/http-api/) · [Axum embedding](https://docs.mistralrs.dev/guides/rust/embed-in-axum/)
- **SMG** is a useful reference for OpenAI and Anthropic adapters that share an engine boundary. Its routing stack serves a wider deployment model. [SMG](https://github.com/smg-project/smg)
- **candle-vllm** is a second reference for local inference behind OpenAI-shaped HTTP. Its own inference backend is outside this port. [candle-vllm](https://github.com/ericlbuehler/candle-vllm)

The implementation uses Hyper and Tokio around the repository's line protocol. The first Axum build linked AVX2 variants through `memchr`. The standalone Cargo workspace keeps `serde_json` on its `alloc` feature so a simultaneous engine build cannot re-enable those variants through feature unification.

## First checkpoint

`GET /health` and `GET /api/health` report engine readiness. The authenticated `/v1/models` and `/models` routes list or retrieve the configured model. `POST /internal/generate` accepts explicit Qwen4 prompt token IDs and returns token IDs plus finish metadata as JSON or SSE. With `stream: true`, each SSE data payload is a JSON token, done or error event. The done event reports completion, prompt and reused token counts. Stream close before a terminal event indicates an incomplete response.

The listener binds to loopback and requires `STRATA_API_KEY` for discovery and generation. It accepts Bearer or `x-api-key` headers. The internal endpoint uses greedy decoding by default and rejects requests whose prompt plus requested output exceeds the reported context. A busy engine returns 429. On SSE disconnect the worker sends STOP and drains to a terminal event before admitting a new request. A failed child makes health return 503. On child failure the frontend marks readiness unavailable, reaps the child and retries with backoff from one to 30 seconds. It reports the context from the new child’s READY message.

Run the GPU-free smoke test:

```sh
cargo build --locked --release --manifest-path crates/strata-api/Cargo.toml --target-dir target
cargo test --locked --manifest-path crates/strata-api/Cargo.toml --target-dir target
```

The smoke test runs HTTP/1.1 over an in-process duplex connection against a mock subprocess. The local sandbox denied creating an IPv4 socket, so the smoke test does not verify a live TCP listener.

To use a real test engine, export a separate trial key and follow the shared GPU rules in `AGENTS.md`. Supply the engine executable and paths explicitly:

```sh
target/release/strata-api 127.0.0.1:8097 qwen4 -- \
  target/release/strata-wm --serve --gpus 0,1 --max-context 2048 \
  "$TRUNK_GGUF" "$PLE_GGUF"
```

## Native chat checkpoint

Set \`STRATA_API_TOKENIZER\` to the Q6 pack's \`tokenizer\` directory. The frontend reads the vocabulary, token types and ranked merges and implements the text-only Qwen4 template. \`POST /v1/chat/completions\` supports JSON and SSE with reasoning deltas, function calls, usage, stop strings and Qwen4 sampling defaults. Named and required tools can be forced with thinking off. The in-memory HTTP smoke uses the real pack and a mock engine to verify split Unicode, stop handling, tool calls, EOS suppression and SSE termination.

Compare prompt text, token IDs and decoded bytes against pinned Python with these commands. Set \`STRATA_PYTHON\` to a Python interpreter with \`regex\` and \`jinja2\` installed and \`PINNED_TERMINAL\` to the pinned upstream checkout's terminal directory.

\`\`\`sh
oracle=$(mktemp)
"$STRATA_PYTHON" bench/serve/rust_prompt_oracle.py "$PINNED_TERMINAL" "$STRATA_API_TOKENIZER" >"$oracle"
STRATA_API_PROMPT_ORACLE="$oracle" cargo test --offline --locked \
  --manifest-path crates/strata-api/Cargo.toml --target-dir target -- --include-ignored
\`\`\`

## Cutover gates

1. Load the Q6 tokenizer pack natively and match Python prompt text, prompt IDs and byte decoding over representative chat transcripts. Use the pack's actual vocabulary, token types, merge order and Qwen4 dialect.
2. Implement OpenAI Chat Completions with streaming and non-streaming output. Compare reasoning, tools, stop sequences, malformed requests, usage, errors and prefix reuse against A2 with a deterministic engine. Use the client inventory to prioritize Anthropic Messages and OpenAI Responses.
3. Compare health, admission, long-context limits, engine failures, restart and operational probes on a staging listener. Verify the Westmere release binary with objdump. Run real two-card Q6 token parity and interleaved A/B API timings with the same prompts, model and effective sampling. Get the owner's approval before changing services.
