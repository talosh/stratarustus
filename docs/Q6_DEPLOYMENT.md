# Q6 deployment and rollback (q6-rc2 in production)

**Production runs q6-rc2 with embeddings since 2026-12-13** (owner-approved cutover). It replaces nothing: the previous profiles and the upstream installation are untouched and stay available as rollback. Changes to services, units and the host's control scripts remain the owner's decision; nothing in this repository installs or changes them by itself. Qualification: [Q6_RC2_PROPOSAL.md](Q6_RC2_PROPOSAL.md) (RC2) and [Q6_PRODUCTION_QUALIFICATION.md](Q6_PRODUCTION_QUALIFICATION.md) (RC1). Host paths are placeholders; `$PROD_RC2` is the install directory.

**Latest deployment, 2026-12-16 (owner-directed):** ChatUS `0.5.59` from `stratachatus` `a4875574ebc1` was built (`cargo build --release --locked`) and installed as `/usr/local/bin/chatus`, SHA-256 `56e45bf5609ff9c1f71982f6d5b6494d13f418b8ad96630f1d2251989ddce733`; prior binary backup: `/usr/local/bin/chatus.bak-before-a487557`. Strata `seamless` `aa2c0221f8b8` was rebuilt with `WM_CUDA_ARCH=sm_61 cargo build --release --offline`; `tools/check_isa.sh` reported 0 VEX/EVEX. Installed engine SHA-256 `ef1ed83b0dcbb135ef888bac26414352414ae348d8285f1af5125072e9936c69`; installed `seamless.py` SHA-256 `4f54ab3c7edbba9d8aa1ae14f47ab20db454f52e476ba3ed161a080cb790727d`. `run-rc2.sh` exports `STRATA_SEAMLESS_PREWARM=1`; ChatUS config sets `[context] keep_thoughts = 2`. `rc2-96k` was restarted only after GPU utilization was 0, engine logs were idle and the seamless job was null; it returned healthy in ~36 s. `/health` reports loaded and seamless opt-in, and the process environment contains prewarm=1. `/v1/seamless` returned `{"mode":"opt-in","started":false}`. Backups: `$PROD_RC2/bin/strata-wm.bak-before-aa2c022`, `$PROD_RC2/terminal/serve/seamless.py.bak-before-aa2c022`, `$PROD_RC2/run-rc2.sh.bak-before-aa2c022`, and `~/.config/chatus/config.toml.bak-before-a487557`. ChatUS was not running during installation. To roll back, restore those engine/module/launcher/config backups and restart `rc2-96k`; restore the prior executable from its backup.

## What is deployed

- **Overnight trial since 2026-12-14 22:48 (owner-directed): split activation mode.** Engine `p5k-prec` 7e7cbdc (binary sha256 `8fb04bc6b644aafb…`, ISA 0 VEX/EVEX); all three profile configs add `WM_ACT=x2f WM_ACT_PREFILL=x2` (EXPERIMENTS PP-15; docs/P5000_ACTIVATION_PRECISION.md). Installed at the owner's request **without** the deployment qualification (`bench/prec/ppdeploy.sh`: int8 bytes vs production, x2f / split bytes vs the measured binary) or PP-18 (MTP acceptance over many prompts); both are still to run. Smoke test on production: auth 401 / 200, two-turn chat (resume path), embeddings, 76,479-token prompt TTFT 69.9 s, ~74 t/s decode, needle found, lowest free VRAM 136 / 152 MiB (int8 at 94K: 182 / 166), no errors. **Rollback**: copy `retired/strata-wm.p5k-s2-4186337c` to `bin/strata-wm`, restore `serve/strata-rc2-*.json.bak-20261214` and `retired/VERSION.p5k-s2`, then `sudo llama-ctl use rc2-96k`. Removing the two `WM_ACT` keys alone gives int8 behaviour on the new binary.

- **Engine:** `strata-wm --serve` from branch `p5k-s2` db3b305 (since 2026-12-13 12:10, owner-approved; rtx6000-s2 with its T022 race fixes, T014 / T015b on; qualification EXPERIMENTS.md S2P-1..5). The installed binary is the one that passed those checks (sha256 `4186337cba64ea80…`). Rollback: the RC2 binary (`066fbd25e91c7364…`, rc2-gen d7a9eb0) is kept as `$PROD_RC2/retired/strata-wm.rc2-066fbd25`; copy it back to `bin/strata-wm` and restart the profile. Same unit, profiles and config. `tools/check_isa.sh` must report 0 VEX/EVEX instructions (the Westmere host has no AVX).
- **Front end:** upstream `serve/server.py` from the pinned clone (`UPSTREAM.lock`), copied into the install as `terminal/` (`git archive` of the pinned commit). It provides the tokenizer, chat template, thinking, tool calls and streaming, and drives the engine over the line protocol. Python: the existing upstream virtualenv.
- **Model:** Qwen4-35B-A3B UD-Q6_K_XL: `trunk40-UD-Q6_K_XL.gguf`, the PLE shard, and `mtp-rt/` (the drafter) in the model directory. Weights are never copied into the repository.
- **Embeddings:** the engine's embedding service (EM6, [EMBED.md](EMBED.md)) on 127.0.0.1:8095: model `bge-small-en-v1.5` (Q8_0), OpenAI `/v1/embeddings`, no key. This is the API llama-chat uses, so llama-chat needs no change. The model file must be at `embed-models/bge-small-en-v1.5-q8_0.gguf` in the serve directory (the engine's default relative path) or be passed with `--embed-model`; without it the engine logs `[embed] not started` and runs without embeddings.

## Profiles

Switch with `sudo llama-ctl use <profile>`. Exactly one LLM unit runs and is enabled at boot.

| Profile | Aliases | Unit | Context | KV | Notes |
|---|---|---|---|---|---|
| **`rc2-96k`** (default) | `rc2`, `wm`, `wm-q6-2x`, `q6-rc2`, `96k` | `strata-rc2@96k.service` | 98,304 | fully resident (`WM_KV_STORAGE=resident`) | fastest; measured below |
| `rc2-112k` | `112k` | `strata-rc2@112k.service` | 114,688 | auto | not yet started in production |
| `rc2-128k` | `128k` | `strata-rc2@128k.service` | 131,072 | auto | tightest VRAM; not yet started in production |

- **Why the larger choices are not resident.** Resident KV at 96K already leaves only 166 MiB free on card 1 at the peak of a full prompt (with the embedder loaded). Each 16K tokens of KV costs about 125 MiB more, so resident KV would leave about 40 MiB at 112K and does not fit at 128K.
- **Auto mode** pages KV during the prompt and promotes it to resident buffers when it fits, so decode runs resident; past the headroom it demotes to paged (exact, about 5% slower decode) instead of failing. This is the mode qualified at those sizes: the 128K sweep promoted with 106–114 MiB free per card, and 128K under the 262,144 ceiling with 64–70 MiB.
- **Embeddings at 128K.** The embedder loads onto the GPU only while 384 MiB stays free and releases when the engine needs the memory, so near the 128K edge embeddings run on the CPU (about 75 ms per query) instead of the GPU (2–3 ms).

## Install layout (`$PROD_RC2`)

| Path | What |
|---|---|
| `bin/strata-wm` | the qualified engine binary |
| `terminal/` | upstream front end at the pinned commit |
| `run-rc2.sh` | launcher; `$1` = 96k / 112k / 128k. From `config/serve/run-rc2.sh.template` |
| `serve/strata-rc2-{96k,112k,128k}.json` | run configs, rendered from `config/serve/strata-wm-q6.json.template` (exe, cwd, tokenizer, log, port 8080, `--max-context`, `--embed-port 8095`; `WM_KV_STORAGE=resident` in the 96K config's `env`) |
| `serve/embed-models/bge-small-en-v1.5-q8_0.gguf` | the embedding model |
| `serve/home/`, `serve/logs/` | front-end state; `logs/engine.log` |
| `VERSION` | tag, engine commit, binary hash, upstream commit |

The unit is `/etc/systemd/system/strata-rc2@.service`, from `config/serve/strata-rc2@.service.template`.

- The launcher reads the API key from the host's existing key file at start and passes it as `STRATA_API_KEY`. The key is never written anywhere new.
- The front end runs with `STRATA_KEEP_LEFTOVERS=1` and `STRATA_OOMD_ROOM=0` (as in staging); systemd cleans up the engine with the unit.
- The API binds 127.0.0.1 (the upstream default), as before.

## Host integration

The host's `llama-ctl`, `trainctl` and `llama-guard.sh` know the three profiles: their units, both GPUs, a 54 GiB RAM need (peak host RSS 52.9 GiB at 252K), and the unit lists they stop on every switch. The versions before RC2 are kept as `.bak-20261212`, and the single-profile versions of 2026-12-12 as `.bak-20261213`.

- **Training eviction needs a driver restart.** The running trainctl driver keeps the copy of `trainctl` it started with. Until `train-driver.service` is restarted, a training job that needs RC2's VRAM waits in the queue instead of evicting RC2; nothing launches on top of it, because the driver gates on actual free VRAM.
- **The coding console has no model-map entry for the rc2 profiles** (like `qwen4-q6-2x` before). Switching models from the console therefore does not select RC2, and `llama-model-sync` leaves an rc2 profile alone. Use `llama-ctl` directly.
- `strata-wm-q6-2x.service` (the single rc2 profile of 2026-12-12) is retired; switches still stop it if present.

## Measurements on production (2026-12-13)

94,019-token prompt through the API, `reasoning_effort` off, 71–77 completion tokens:

| KV mode at the 96K ceiling | TTFT | Decode | Lowest free VRAM, card 0 / card 1 |
|---|---|---|---|
| auto (paged, then promoted) | 85.2 s | 93.0 t/s | 514 / 506 MiB |
| **resident** | **83.1 s** | 91.1 t/s | 182 / 198 MiB at the prefill peak; 518 / 508 MiB in decode |
| resident, while embedding requests run every 0.5 s | 82.8 s | 90.7 t/s | 182 / 166 MiB |
| resident, same prompt again, sampled (checkpoint restore) | 0.3 s | 95.8 t/s | 518 / 508 MiB |

- Decode differences are within noise at this length.
- Embeddings during that prompt: 196 / 196 answered, p50 10.7 ms, max 37 ms (2.2 ms idle).
- Embedding vectors: 384 dimensions, unit norm. They match the vectors llama.cpp stored in llama-chat's memory at cos 0.9998 (the int8 storage), so existing memories need no re-embedding.
- No `cuda error` or `[serve] ERR` lines in the engine log.

## Install or upgrade (owner-approved changes only)

1. Build the tag (`cargo build --release --offline`), run `tools/check_isa.sh` and the gates; install the binary that was qualified.
2. Create `$PROD_RC2`: `bin/`, `terminal/` (`git -C upstream/strata archive HEAD terminal`), `serve/home`, `serve/logs`, `serve/embed-models/` with the embedding model.
3. Render the three configs and the launcher from the templates; set `WM_KV_STORAGE=resident` only in the 96K config.
4. Install `strata-rc2@.service`, add the profiles to `llama-ctl`, `trainctl` and `llama-guard.sh` (keep backups; replace files atomically: the trainctl driver is a long-running bash process), `systemctl daemon-reload`.
5. `sudo llama-ctl use rc2-96k`: stops the current LLM unit, enables only the new one, waits for `/health` (about 40–50 s load).
6. Check `/health` and `/v1/models` with the key, a request without the key (401), one chat request, `curl 127.0.0.1:8095/v1/models` and one embedding, and `[embed] listening` in the engine log.
7. Restart `train-driver.service` while its queue is empty, so training jobs can evict the LLM again.

## Rollback

- `sudo llama-ctl use qwen4-q6-2x` starts the previous upstream profile (untouched). No state needs migrating: clients re-send conversations, engine checkpoints live in process memory, and the embedding service has no index.
- **The previous profile serves no embeddings**: `llama-embed.service` (llama.cpp, CPU) is masked since 2026-12-11. Embeddings on :8095 exist only while an rc2 profile runs. To keep them during a rollback the owner would unmask and start `llama-embed.service`.
- For a suspected RC2-specific fault, each RC2 change has a run-time switch (Q6_RC2_PROPOSAL.md), set in the profile config's `env`.

## Known limits

- **One sequence at a time.** Requests queue in the front end.
- **No picture input** (`image` requests get a clean error).
- **rc2-112k and rc2-128k have not run in production yet.** Their mode is the one qualified at those sizes; check them with a long prompt when the GPUs are free.
- **At 128K, free memory is tight** (64–114 MiB per card after promotion). Long generations past the headroom demote KV to paged instead of failing, and embeddings fall back to the CPU.
- **Decoded history is not bitwise equal to the same tokens prefilled** (CORRECTNESS.md, L6 scope notes). Output stays deterministic.
