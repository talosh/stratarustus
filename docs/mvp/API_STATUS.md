# A2 API front end: status

Compatibility API for Q6. Brief: `docs/mvp/A2_API_BRIEF.md`.

## How to run

- Host settings live outside Git in `$STRATA_WM_SERVE_DIR/serve.env` (template: `config/serve/serve.env.template`).
- `tools/serve.sh start|stop|status|run CMD`:
  - renders `config/serve/strata-wm-q6.json.template` into the serve dir;
  - starts upstream `serve/server.py --engine strata` on 127.0.0.1:8097, `--no-api-key`;
  - the engine is `target/release/strata-wm --serve` with `WM_Q8_PLANES=1 WM_GRAPH=1`. The smoke check enables token-ID tracing for its own run;
  - the server holds `flock $GPU_LOCK` from GPU preflight to shutdown and checks for active GPU clients and production before launch;
  - `HOME` / `XDG_CONFIG_HOME` point into the serve dir, with `STRATA_KEEP_LEFTOVERS=1` and `STRATA_OOMD_ROOM=0`. The server writes no state elsewhere, sweeps no other engines and drops no page cache.
  - `start --mock` runs upstream's mock engine (no GPU).
- Smoke: `STRATA_WM_SERVE_DIR=... bench/serve/api_smoke.sh [out]`. It runs the API checks, then `strata-wm generate` for the greedy check (both under the lock).

## Done

1. **Launcher + config template** (`tools/serve.sh`, `config/serve/`). READY in about 50 s (engine load 49 s).
2. **Protocol gaps** (`crates/strata-wm/src/serve.rs`):

   | What server.py sends or expects | Before | Now |
   |---|---|---|
   | `logprobs=K`, `allowed=` (OpenAI `logprobs` / `top_logprobs`) | `ERR unsupported key` → 400 | implemented: an `LP` line after each `T`, in upstream's format (raw logits, before bias / penalties / temperature); such a request runs the host-logits path |
   | `logit_bias=id:v,...` (server checks `INFO logit_bias=1`) | server 400 "engine does not support token biases" | implemented: added before the penalties, -100 = banned, validation as upstream `parse_logit_bias`; `INFO logit_bias=1` |
   | `ckpt=0`, `pin=N`, `cvec=0/1` | `ERR unsupported key` | accepted and ignored. They are hints for upstream's checkpoint / prefix pin / control vector; none of them changes what we compute |
   | `img_keys=`, `image=` | ERR | clean ERR "no picture reader" (the server already refuses images: `images=0`) |
   | `hold=` | ERR | clean ERR. Never sent: READY does not offer `hold` |
   | `VRAM` | `ERR unknown command` | unchanged. The server answers `POST /v1/vram` with 400 "this engine cannot resize its VRAM use" by itself |
   | `SAVE` / `RESTORE` (slots) | `ERR unknown command` | unchanged. Off unless the server gets `--slot-save-path` (501 by default) |
   | context overflow | engine `ERR context` | the server checks first: 400 "requests are never truncated"; `max_tokens` over the room is shortened to the room (upstream `fit_max_tokens`) |

   Also: a `[serve] GEN prompt n ... resident r common c -> resume|fresh` line per request on stderr (the engine log). `WM_SERVE_TRACE=1|ids` adds the first prompt/resident mismatch and each request's ids.
3. **Smoke suite**, `bench/serve/api_smoke.{sh,py}`: 18/18 plus greedy == generate pass. Run `smoke2`, on this commit's `serve.rs` (results in the serve dir, outside Git):
   - `/health`, `/v1/models`; non-stream; stream (same text as non-stream, greedy); thinking on (reasoning + answer) and off (no reasoning);
   - tool call `get_weather{"city":"Paris"}` → tool result → answer uses it;
   - second turn, thinking off: `RESUME 36`, `cached_tokens 36`;
   - disconnect after 10 deltas → engine `finish=cancel` (13 tokens made), next request in 0.4 s;
   - over the context → 400, engine still up; `max_tokens` 5000 → shortened, finish `length` at 2040/2048; no `max_tokens` near the end → finish `length`;
   - logprobs (top 3); `logit_bias` -100 on the greedy first token changes the answer;
   - greedy through the API == `strata-wm generate --tp` ids (73 tokens, 34-token prompt).
4. **Measured through the API** (run `a2-api-warm-20261210`; table in BENCHMARKS.md "API (A2)"). Thinking on, 2048 context, 3 rotated reps:
   - greedy decode 106 / 111 / 106 t/s (short / code / doc1k), against production's logged 64–72 t/s on the same short / code prompts (unverified: not ABBA, context 262144 there);
   - sampled 93 / 96 / 92 t/s;
   - TTFT 0.46–0.54 s for 50–65-token prompts (production log: 0.55–0.77 s);
   - TTFT 6.3 s for a 1247-token prompt (199 t/s prompt reading, A4).
5. This file is kept current.

## Integrated live check

- [A2-LIVE](../../bench/runs/a2-q6-live-20261210/summary.json) passed all 18 HTTP checks with Q6
  at 2,048 context and MTP on. The API and direct generator emitted the same 72 IDs from the
  same 34-token prompt. The staging launcher shut down after testing.
- The offline release protocol tests, shell syntax, JSON rendering and Westmere ISA scan also passed.
  Longer context depends on A3.

## QUESTIONS FOR THE LEAD

1. **Multi-turn with thinking on re-reads the whole conversation.**
   - The Qwen4 template drops earlier turns' `<think>` from the history, so turn 2's prompt does not extend what the engine holds.
   - The recurrent (GDN) state cannot be rewound, so `serve.rs` starts fresh.
   - Upstream fixes this with a checkpoint at the end of each prompt: a state snapshot. `wm-engine` has no state copy (`AnyState` snapshot / restore), and A2 must not change `wm-engine`.
   - Proposal: `AnyEngine::snapshot(&AnyState) -> AnyState` (device copy of the GDN, conv and KV buffers) plus a "prompt-end checkpoint" in `serve.rs`.
   - Owner: the lead (or A4, which touches prefill anyway). Today it costs prompt-read time only: answers are exact.
   - For scale: production's thinking-on conversation (arm `q4-q6-2x-20261209`) reuses 10.5K tokens per turn (`cache_n` 10499–10569), so a turn costs 0.3 s of prompt instead of 13 s.
2. **Context in the template.**
   - `config/serve/strata-wm-q6.json.template` passes `--max-context 2048`, and the engine caps it at `wm_cuda::ATTN_MAX_CTX` anyway.
   - When A3 lands, raise it there: the server reads the real value from `READY`.
