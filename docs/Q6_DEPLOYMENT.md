# Q6 deployment and rollback (release candidate)

This describes how the Q6 release candidate is deployed and rolled back. **Cutover is the owner's decision.** Nothing in this repository installs a service, changes a running service, or touches the production installation. The staging runs in Q6_PRODUCTION_QUALIFICATION.md used only `tools/serve.sh`, under the GPU lock, on a separate port.

## What is deployed

- **Engine:** `strata-wm --serve`, built with `cargo build --release --offline` from the tagged commit. Check the binary with `tools/check_isa.sh`: it must report 0 VEX/EVEX instructions (the Westmere host has no AVX).
- **Front end:** upstream `serve/server.py` from the pinned clone (`UPSTREAM.lock`). It provides the tokenizer, chat template, thinking, tool calls and streaming, and drives the engine over the line protocol.
- **Model:** Qwen4-35B-A3B UD-Q6_K_XL.
  - `trunk40-UD-Q6_K_XL.gguf` and the PLE shard.
  - `mtp-rt/` (the drafter) in the model directory.
  - Weights are never copied into the repository.
- **Embeddings:** the in-process embedding service (EM6) on `EMBED_PORT`, released automatically when the engine needs the memory.

## Configuration

`config/serve/strata-wm-q6.json.template`, rendered by `tools/serve.sh` from `serve.env`. The host-specific `serve.env` lives outside Git.

| Setting | Release value | Notes |
|---|---|---|
| `MAX_CONTEXT` | 262144 | KV promotion is sized to occupancy (C10), so a large ceiling no longer costs decode speed at 96K–128K |
| `EMBED_PORT` | the production embedding port at cutover; 8098 on staging | |
| `WM_Q8_PLANES=1 WM_GRAPH=1` | set by the template | |
| MTP | on (engine default) | depth 3, chain cut 0.8 (Q6F-D2) |
| KV | f16 storage, auto paged past 64K, promoted to resident when it fits | |
| Activations | int8 (DP4A) | the owner-accepted default. `WM_ACT=x2` is the near-exact opt-in (slower; CORRECTNESS.md, E091) |

The API binds 127.0.0.1 without a key on staging. A production front end must keep its existing authentication. The API key lives in the production configuration, never in this repository.

## Cutover (owner-run)

1. Build and audit the tagged commit: `cargo build --release --offline`, then `tools/check_isa.sh`, then `cargo test --release`.
2. Render the configuration for the production port and embedding port. Keep the existing API-key setup.
3. Stop the current production service through the host's own service manager or profile switch, so both cards are free.
4. Start the new service. `config/serve/strata-wm-q6.service.template` is a starting point; fill in the paths and install it only with the owner's approval.
5. Wait for `/health` to report `loaded: true` (about 35–45 s load).
6. Run `bench/serve/api_smoke.py` against the production URL (it needs `WM_SERVE_TRACE=ids` only for its trace check). Run one embedding request on the embedding port.
7. Watch the engine log for `cuda error` or `[serve] ERR`, and `nvidia-smi` for memory, during the first hour.

## Rollback

The previous production installation is not modified by any of this, so rollback is a service switch:

1. Stop the strata-wm service (the server sends QUIT to the engine; the GPU lock and both cards are released).
2. Start the previous production service or profile.
3. Check its `/health` and one chat request.

There is no persistent state to migrate:
- Conversations are re-sent by clients.
- Engine checkpoints live in process memory.
- The embedding service has no index.

## Production deployment of q6-rc2 (owner-approved, 2026-12-12/13)

- Installed as its own profile beside the previous ones: `llama-ctl use wm-q6-2x` (aliases `wm`, `rc2`, `q6-rc2`), unit `strata-wm-q6-2x.service`, the only LLM unit enabled at boot. Install directory `$PROD_RC2`: the qualified binary (sha256 066fbd25e91c7364...), the pinned upstream `terminal/`, the rendered config and the launcher.
- The launcher reads the API key from the host's existing key file at start and passes it as `STRATA_API_KEY`; the key is stored nowhere new.
- **Owner settings:** `--max-context 98304` (96K) and `WM_KV_STORAGE=resident` (KV for the whole ceiling allocated at load: no paging, no promotion upload). Measured on production with a 94,019-token prompt:
  - resident: TTFT 83.1 s, free VRAM 182 / 198 MiB at the prefill peak and 518 / 508 MiB during decode;
  - auto (paged, then promoted): TTFT 85.2 s, free VRAM 514 / 506 MiB;
  - decode equal within noise (91-96 t/s over ~75 tokens).
- The host's control scripts (`llama-ctl`, `trainctl`, `llama-guard.sh`) know the profile; their previous versions are kept as `.bak-20261212`. The running trainctl driver picks up the profile at its next restart; until then a training job that needs RC2's VRAM waits in the queue instead of evicting it.
- **Embeddings are served** on 127.0.0.1:8095 (EM6, model `bge-small-en-v1.5`, no key, the API llama-chat already uses): `embed-models/bge-small-en-v1.5-q8_0.gguf` in the serve directory, the engine's default relative path (2026-12-13; the first start lacked it, as did the staging qualification).
  - 384 dimensions, unit norm; cos 0.9998 against the vectors llama.cpp stored in llama-chat's memory (int8 storage), so existing memories need no re-embedding.
  - During a 94,019-token prompt plus decode: 196 / 196 embedding requests answered (p50 10.7 ms, max 37 ms; 2.2 ms idle); the LLM's TTFT and decode unchanged; free VRAM at the prefill peak 182 / 166 MiB (the embedder's 32 MiB on card 1), no errors.
- Rollback: `llama-ctl use qwen4-q6-2x` (the previous upstream profile, untouched).

## Known limits of this release

- **One sequence at a time.** Requests queue in the front end.
- **No picture input** (`image` requests get a clean error).
- **Free memory at the 128K + MTP edge is tight.**
  - After promotion with minimal headroom, about 40–70 MiB per card remain.
  - Long generations past the headroom demote KV to paged (exact, about 5% slower decode) instead of failing.
- **Decoded history is not bitwise equal to the same tokens prefilled** (CORRECTNESS.md, L6 scope notes). Output stays deterministic.
