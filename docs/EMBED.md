# strata-embed — embeddings for llama-chat memory

`crates/strata-embed` replaces `llama-embed.service` (llama.cpp `llama-server --embedding`, bge-small-en-v1.5 Q8_0,
CPU, 2 threads, `127.0.0.1:8095`) with our own Rust service and CUDA kernels. It serves the same model and the same
OpenAI-compatible API, so llama-chat needs no change (`[servers.embed] url = "http://127.0.0.1:8095/v1"`,
`embedding_model = "bge-small-en-v1.5"`, 384 dimensions as stored in `memory.db`).

Status (2026-12-13): **in production** inside the q6-rc2 engine on 127.0.0.1:8095 (every rc2 profile; docs/Q6_DEPLOYMENT.md). Its vectors match the ones llama.cpp stored in llama-chat's memory at cos 0.9998, so existing memories need no re-embedding. During a 94K-token prompt it answered 196 / 196 requests (p50 10.7 ms; 2.2 ms idle). The model file must be at `embed-models/bge-small-en-v1.5-q8_0.gguf` in the engine's working directory or be given with `--embed-model` (staging: `EMBED_MODEL` in `serve.env`); otherwise the engine logs `[embed] not started`.

Earlier (2026-12-11): merged into main and **hosted inside the engine** (`strata-wm --serve`, on by default; EM6).
The standalone binary remains for `check` / `bench` and for running without the engine. The owner retired
llama.cpp's `llama-embed.service` on 2026-12-11 (stopped and masked; unit backed up outside /etc): embeddings on
127.0.0.1:8095 are now the engine's job and exist while `strata-wm --serve` runs.

## On the CPU (default since 2026-12-21, EM7)

The owner moved embeddings off the cards (SC144-12): `device.backend = "cpu"` is the default, and production sets it
explicitly (`serve/embed-cpu.toml`). The CPU serving path (`src/cpu_sse.rs`; `cpu.rs` stays the f32 reference):

- weights expanded from Q8_0 to f32 once at start (the values the reference dequantises per row; 81 MiB, ~40 ms);
- linear layers as a blocked GEMM, 4 x 8 SSE micro-kernel, over a persistent pool (`cpu_threads`, default 6, at
  `cpu_nice` 10; threads spin 100 us between rounds, then sleep); every input of a request goes through each layer
  together (passes of up to 4096 tokens);
- attention per (input, head, 64 queries) with the same kernel, K / V packed once per (input, head) and layer;
- exp (Cephes) and GELU through erfc (Numerical Recipes `erfcc`) vectorised, LayerNorm as the reference (f64 sums).

Accuracy (`strata-embed check`, 13 inputs): 1 - cos vs the reference <= 3.8e-13, max |diff| 2.0e-7; batched =
one by one exactly. Speed (`bench/runs/em7-cpu-20261221`, host loaded by other jobs, load average 7-11):

| | query (~20 tokens) | 8 x ~430 tokens |
|---|---|---|
| reference, 6 threads | 56 ms | 19.0 s |
| SSE path, 6 threads | 14-16 ms | 2.13-2.16 s |
| SSE path, 8 threads | 12-14 ms | 1.7-2.0 s |

LLM decode at 30K with embedding batches posted back to back: 107.0 / 108.1 vs 107.7 / 108.6 t/s quiet (-0.6%,
same ids); a batch takes 2.2-2.6 s over HTTP meanwhile (`interference/`). The GPU path below remains, opt-in
(`backend = "cuda"`). Flags for the engine host: `--embed-backend`, `--embed-cpu-threads`, `--embed-cpu-nice`,
`--embed-cpu-kernel`.

## In the engine on the GPU (opt-in since EM7; the default before)

`strata-wm --serve` loads the embedding model (CPU side, ~50 ms) after the LLM and serves the same API on its own
threads. The device state lives on the engine's second card **inside the engine's CUDA context** (no second context:
+32 MiB on GPU 1 while loaded, vs ~98 MiB for the standalone process on a P5000), loaded on the first request and
released after `idle_release_secs`. It stays out of the engine's way:

- it loads only if `min_free_mib` (384) stays free; otherwise the request runs on the CPU (2 threads, ~75 ms/query);
- when the engine is short (a prefill chunk below 2048 rows, or C8 KV promotion that does not fit), it asks the
  embedder to release first (`wm_cuda::guest_register` / `guest_release`); the embedder then stays on the CPU for
  30 s before trying the GPU again;
- no device limits are touched and nothing resets the device (`shared_context`); its stream is non-blocking.

| Flag (serve) | Default | |
|---|---|---|
| `--embed-port N` | 8095 | listen on 127.0.0.1:N |
| `--embed-listen ADDR` | 127.0.0.1:8095 | |
| `--embed-config FILE` | (none; or `STRATA_EMBED_CONFIG`) | the `strata-embed.toml` keys |
| `--embed-model GGUF`, `--embed-gpu N`, `--embed-act`, `--embed-residency`, `--embed-idle-release S`, `--embed-min-free-mib N` | from the config | |
| `--no-embed` / `WM_EMBED=off` | on | |

A bind failure (port taken) or a missing model is logged and the engine runs without embeddings.

P5000 (GPU 1, standalone `check` / `bench`): accuracy as below (x2 1 − cos 2.3e-9); x2 query 1.62 ms, 8 × ~430
tokens 52 ms (66k tok/s); process 98 MiB (context ~68 MiB + arena 30 MiB). In-engine over HTTP: first request
17 ms, warm 2.7–2.9 ms; GPU vs CPU-fallback vectors 1 − cos ≤ 1.4e-9.

## Design

| Part | Choice | Why |
|---|---|---|
| Model | bge-small-en-v1.5 from the existing GGUF (any llama.cpp `bert` GGUF: head dim 32 or 64, Q8_0 / F16 matrices) | the stored vectors stay valid; 33M parameters |
| Tokenizer | HF `BertTokenizer` (BasicTokenizer + WordPiece) in Rust; vocab from the GGUF (`▁x` → `x`, `x` → `##x`); Unicode classes generated from Python `unicodedata` 15.0 by `tools/gen_bert_unicode.py` | same rules as the model's training tokenizer, no Unicode crate |
| Weights on the GPU | transformer matrices only, Q8_0 as stored (21.75 MiB); token / position / type tables stay in host RAM and only the gathered rows are uploaded (like the engine's PLE rows) | −12.4 MiB of embedding table |
| Activations | `x2` (the engine's E091 / E107 two int8 planes, fixed residual scale s1/256, one DP4A chain) by default; `int8` (one plane) and `f32` (exact reference) | DP4A on sm_61; near-exact |
| Planes produced in place | LayerNorm, the attention output (one 32-value head row = one block) and the FFN-up GEMM epilogue write planes directly; no separate quantise pass, no f32 FFN buffer | fewer launches, smaller scratch |
| GEMM | 64×64 tiles, 256 threads, 4×4 outputs per thread, next K block prefetched in registers; optional `q4` weights unpacked with `__vsub4` | |
| Attention | bidirectional, one thread per query row, online softmax over 64-key shared-memory tiles; variable-length sequences packed with no padding | no T×T buffer |
| Memory | one device arena (weights + scratch for `max_batch_tokens` rows); stack, printf and heap limits 0 (every kernel has a 0-byte stack frame) | stack 1 KiB cost 72 MiB on a 72-SM card |
| Residency | on demand: the context is created on the first request and destroyed after `idle_release_secs` → 0 MiB while idle (3 MiB driver bookkeeping) | called occasionally |
| Device | `gpu = 1`; the process narrows `CUDA_VISIBLE_DEVICES` to that card so GPU 0 is never touched. An explicit `CUDA_VISIBLE_DEVICES` is respected: `gpu` is looked up in its list, a list of one card is the card pinned, anything else fails at start | card 0 is the tight one at long context (C8b) |
| Engine interplay | loads only if `min_free_mib` (384) stays free; otherwise CPU fallback (30 s before retrying the GPU). A device error at run time takes the same path: the context is dropped, the request is answered on the CPU, the card is not tried again for 30 s | the engine plans prefill chunks and KV promotion from free VRAM (E104, C8) |
| HTTP | hyper + tokio, alloc-only `serde_json` (the engine workspace too: its std feature pulls memchr's AVX2 code); Westmere-only, 0 VEX instructions | AGENTS.md rule 9 |

API: `POST /v1/embeddings` (also `/embeddings`, `/embedding`) with `input` as a string, strings, token ids or lists of
ids (ids that already start with [CLS] and end with [SEP] are used as sent, others get them; a cut keeps the [SEP]);
`encoding_format` float or base64; `dimensions` must equal 384. `GET /health` (state, `worker`, `queued`, device, arena MiB,
loads, releases, last error; 503 and `"status": "error"` if the worker thread is gone), `GET /v1/models`. The queue holds
32 requests (`STRATA_EMBED_MAX_QUEUE`): the next one gets 503 at once. A request whose client has gone is skipped, or stopped
between chunks of 32 sequences. A panic in a job answers that job with an error and drops the device context; one outside a job
ends the process (the unit restarts it). Optional key (`api_key_env`), Bearer or `x-api-key`. Response header
`x-embed-backend` says where a request ran (`cuda:1` or `cpu`).

## Measurements (RTX 6000 host, GPU 1, 2026-12-11)

Accuracy (`strata-embed check`, 13 inputs incl. Unicode, code and three 500-token chunks; reference = CPU f32 path with
f64 LayerNorm, exact GELU):

| act / weights | 1 − cos, worst input | note |
|---|---|---|
| f32 / q8 | 3.4e-13 | GPU kernels = reference |
| **x2 / q8 (default)** | **2.3e-9** | |
| int8 / q8 | 1.6e-4 | |
| x2 / q4, int8 / q4 | 2.3e-2, 2.2e-2 | opt-in only |

Packed batches equal single passes bitwise in every mode. The reference ranks a paraphrase above an unrelated sentence
(cos 0.81 vs 0.27). Not yet compared with llama.cpp or HF transformers: neither is installed on this host (building the
llama.cpp oracle was not approved this session).

Speed and VRAM (`strata-embed bench`, interleaved rounds; run `embed-e003-20261211`, 1024-row plan):

| act / weights | process VRAM | arena | query (~20 tokens) | 8 × ~430-token chunks |
|---|---|---|---|---|
| **x2 / q8** | **124 MiB** | 30.1 MiB | 1.56 ms | 28.2 ms (121k tok/s) |
| int8 / q8 | 122 MiB | 29.8 MiB | 1.21 ms | 23.5 ms (146k tok/s) |
| f32 / q8 | 126 MiB | 32.8 MiB | 3.32 ms | 52.7 ms (65k tok/s) |
| x2 / q4 | 114 MiB | 20.0 MiB | 1.67 ms | 28.3 ms |
| int8 / q4 | 112 MiB | 19.6 MiB | 1.34 ms | 23.4 ms |

- The rest of the process VRAM is the CUDA context: 98 MiB with stack 0 vs 170 MiB at 1 KiB on this 72-SM card
  (Pascal's 20 SMs reserve less; to measure).
- 2048-row plan (`embed-e002-20261211`): +8 MiB for 13–16% faster chunk batches.
- Cold start: 0.20–0.23 s (context + 22 MiB upload), 0.46 s for the first load in a process. Over HTTP: 3.3 ms warm,
  232 ms right after an idle release.
- Before: llama.cpp CPU, 2 threads, on the production host (`$EXT/embed-bench`, unverified comparison):
  query 36 ms, 8 × 500 tokens 8.45 s at 4 threads under load. CPU fallback here: ~75 ms per query at 2 threads.

## Running

```sh
WM_CUDA_ARCH=sm_61,sm_75 cargo build --offline --release     # workspace member: builds strata-wm and strata-embed
tools/check_isa.sh target/release/strata-embed
target/release/strata-embed check --gpu 1                  # accuracy vs the CPU reference (GPU modes)
target/release/strata-embed bench --gpu 1 --reps 3 --out bench/runs/<run>/results.jsonl
target/release/strata-embed serve --config crates/strata-embed/strata-embed.toml
```

Configuration: `crates/strata-embed/strata-embed.toml` documents every key with its default. Command-line flags
override it. Set `enabled = false` to turn the service off while leaving it installed.

`docs/embed/strata-embed.service` runs the standalone binary instead (only for running embeddings without the
engine; do not run it next to `strata-wm --serve`, both default to 8095). llama-chat's config stays as it is.

## Next

- Measure on the P5000s (context size on Pascal, latency), and with the engine loaded at 8K / 128K.
- In-engine hosting: run the library inside the `strata-wm --serve` process on card 1, sharing its context. That
  would cost about 30 MiB instead of about 120 MiB, but embeddings would then follow the engine's lifetime.
- Optional: a CUDA graph per batch shape for queries (launch-bound at ~1.2–1.6 ms).
