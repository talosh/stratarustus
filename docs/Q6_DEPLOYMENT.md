# Q6 deployment and rollback (q6-rc2 in production)

**Production runs q6-rc2 with embeddings since 2026-12-13** (owner-approved cutover). It replaces nothing: the previous profiles and the upstream installation are untouched and stay available as rollback. Changes to services, units and the host's control scripts remain the owner's decision; nothing in this repository installs or changes them by itself. Qualification: [Q6_RC2_PROPOSAL.md](Q6_RC2_PROPOSAL.md) (RC2) and [Q6_PRODUCTION_QUALIFICATION.md](Q6_PRODUCTION_QUALIFICATION.md) (RC1). Host paths are placeholders; `$PROD_RC2` is the install directory.

**Update, 2026-12-24 00:23 (owner-directed): `rc2-144k` = `13983c4`.** `bench/p5k/update.sh install oomfix`: `bin/strata-wm` `1e1002eb0b0a...` (sm_61 + sm_75), `bin/strata-api` `86e7cb0ae5e2...`, `terminal/serve/seamless.py` and `seamless_memory.md` (the Python fallback), config unchanged. `unified.sh verify` PASS, 64 records, embeddings answer. Rollback: production off, `bench/p5k/update.sh undo oomfix`, `sudo llama-ctl use rc2-144k`.

**Update, 2026-12-23 15:04 (owner-directed): `rc2-144k` on two Quadro RTX 5000.** `bench/p5k/rtx5000.sh install`: `bin/strata-wm` = `99f83a98492d...` (sm_61 + sm_75), config `WM_SPEC_LENIENT=0`, depth 3; server unchanged. `unified.sh verify` PASS, 64 records, embeddings answer. The P5000 version: `*.p5000`; it must not run on these cards (sm_61 only: garbage). Rollback, with the P5000s back in: `bench/p5k/rtx5000.sh rollback`, then `sudo llama-ctl use rc2-144k`.

**Update, 2026-12-23 13:50 (owner-directed): unified engine + Rust server in `rc2-144k`.** `bench/p5k/unified.sh install` from `seamless` `5d8d15f`: `bin/strata-wm` = `2452f93daa7a...`, `bin/strata-api` = `c3e5ed521525...` (both 0 VEX/EVEX), `use-rust` set, `seamless.py`, `seamless_memory.md` and `server.py` updated for the Python fallback, config: `WM_BG_SPEC=1 WM_SHORT_ROWS=0 WM_TAIL_WIN=0`, `sampling_thinking` temperature 1.0. Backups of all of them: `*.bak-before-unified`. `unified.sh verify` PASS, 64 compaction records loaded, embeddings answer. Rollback: `bench/p5k/unified.sh rollback`, then `sudo llama-ctl use rc2-144k`; Python server with the new engine: `STRATA_PROD=... tools/serve/cutover.sh disable`, then the same.

**Update, 2026-12-21 late (owner-directed): EM7 CPU embeddings in `rc2-144k`.** `bin/strata-wm` = `b5dd04ee205a...` (branch `embed-cpu`, check_isa 0 VEX/EVEX; backup `bin/strata-wm.bak-before-em7` = 5d513ba8); `serve/embed-cpu.toml` now `backend = "cpu"`, `cpu_threads = 6`, `cpu_kernel = "sse"`, `cpu_nice = 10` (backup `serve/embed-cpu.toml.bak-before-em7`). Stopped for the staging interference check, then `sudo llama-ctl use rc2-144k`: loaded, `[embed] CPU (SSE) ready ... 6 threads at nice 10`, two embedding requests on the CPU (19 ms), `sc144_smoke.py` PASS. Rollback: restore both backups, `sudo llama-ctl restart rc2-144k`.

**Update, 2026-12-21 evening (owner-directed): SC144-11 engine + SC144-12 embeddings on CPU in `rc2-144k`.** `bin/strata-wm` = `5d513ba89500...` (check_isa 0 VEX/EVEX; backup `bin/strata-wm.bak-before-sc144-11` = 725f326f); `serve/strata-rc2-144k.json` env adds `STRATA_EMBED_CONFIG=/home/agent/stratarustus-q6-rc2/serve/embed-cpu.toml` (`[device] backend = "cpu"`, 4 threads; backup `serve/strata-rc2-144k.json.bak-before-sc144-11`). Production stopped for the staging checks, then `sudo llama-ctl use rc2-144k`: loaded, engine exe and env confirmed, embeddings answered on the CPU, `sc144_smoke.py` PASS. Rollback: restore both backups, `sudo llama-ctl restart rc2-144k`.

**Update, 2026-12-21 (owner-directed): SC144-9 parking + SC144-10 compaction settings in `rc2-144k`.** `bin/strata-wm` = `725f326fb3d1207f...` (`seamless-mem` `65d175d`, check_isa 0 VEX/EVEX; backup `bin/strata-wm.bak-before-sc144-9` = 302df9b1). `run-rc2.sh` exports `STRATA_SEAMLESS_START=65536 STRATA_SEAMLESS_RETAIN=12288` only when the context is 144k (backup `run-rc2.sh.bak-before-sc144-10`). `sudo llama-ctl restart rc2-144k`, /health loaded, engine exe and server environment confirmed, `sc144_smoke.py` PASS. Parking is tested in production by the owner's choice (`WM_PARK=0` turns it off). Rollback: restore both backups, `sudo llama-ctl restart rc2-144k`.

**Update, 2026-12-21 23:43 (owner-directed): engine `seamless-mem` 302df9b1 in `rc2-144k`.** `bin/strata-wm` = SHA-256 `302df9b188e142c1...` (branch `seamless-mem` `d91e210`, check_isa 0 VEX/EVEX); backups `bin/strata-wm.bak-before-sc144mem` (5b2668d0) and `VERSION.bak-before-sc144mem`; config and server unchanged. New defaults (EXPERIMENTS SC144-5..8; opt-outs `WM_MTP_SPLIT1_SHARED=0`, `WM_BG_POOL_LAZY=0`, `WM_BG_RESERVE_MB=0`, `WM_BG_DEMOTE=0`, `WM_CKPT_KEEP_ADOPT=0`). Production was stopped for the staging checks (`sudo llama-ctl use off`), then `sudo llama-ctl use rc2-144k`: /health loaded at 147456, engine exe 302df9b1, `sc144_smoke.py` PASS. Rollback: `cp bin/strata-wm.bak-before-sc144mem bin/strata-wm`, restore the VERSION backup, `sudo llama-ctl restart rc2-144k`.

**Update, 2026-12-20 (owner-directed): `rc2-144k` back to exact MTP acceptance.** The owner saw l03d5 repeat itself a lot.
`serve/strata-rc2-144k.json` now has `WM_MTP_DEPTH=3` and no `WM_SPEC_LENIENT` (SHA-256 `6f484a84...`; backup
`serve/strata-rc2-144k.json.bak-20261220-before-exact`); restarted with `sudo llama-ctl restart rc2-144k` (`llama-ctl use` on the
already-selected profile does not restart). Engine environment confirmed `WM_MTP_DEPTH=3`, no lenient variable; VRAM 14.8 GB per card;
`bench/serve/sc144_smoke.py` against :8080 PASS (thinking T=0.98, non-thinking T=0.7, no `[spec]` lenient line). Rollback: restore
the backup and `sudo llama-ctl restart rc2-144k`.

**Latest deployment, 2026-12-20 06:00 (owner-directed): profile `rc2-144k`.** `tools/seamless/deploy_sc144.sh install` with
`PACE=1`: engine 5b2668d0 (SHA-256 `5b2668d0a9ccfd9786828a7cff6d3735b3364abf6fdefe637fe88a7f00c91395`, 0 VEX/EVEX), `terminal/serve/seamless.py`
`21c2c2ab...`, upstream patch 0003 into `terminal/` (`patch -p2`; `server.py` `abdc6862...`), `serve/strata-rc2-144k.json` (`476952bf...`),
run-rc2.sh exports `STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25`. `llama-ctl`, `trainctl` and `llama-guard.sh` know `rc2-144k`
(backups `/usr/local/bin/*.bak-20261220`). Rollback: `tools/seamless/deploy_sc144.sh rollback` (restores `*.bak-before-sc144`), then
`sudo llama-ctl use rc2-96k`.

**Previous deployment, 2026-12-16 (owner-directed):** production `terminal/serve/` uses seamless oversize-history support from `stratarustus` `origin/seamless` `7a913778eb39`. Installed `server.py` SHA-256 `5d9d9e4e4b861403012a1ad76225bb736f43a2fa4aee865cddea669f11758c38`, `seamless.py` SHA-256 `9a27e8b44300c8684903c6cec3f3752f675cb725bf6023989a4d02ca3fb8aebf`, and `seamless_memory.md` SHA-256 `791dcd36fc8632edec3f36abb7ff90e300c4a74646e4b103086bd093677ec59f`. The previous patch was reversed and the new patch applied; its `/v1/feed` hunk was skipped because this installed server has no `/v1/feed` route. Backups: `$PROD_RC2/terminal/serve/{server.py,seamless.py,seamless_memory.md}.bak-before-7a91377`. After an idle check, `rc2-96k` restarted healthy in ~38 s. `/health` reports loaded, seamless opt-in, `seamless_wait: true` and `seamless_oversize: true`.

ChatUS `main` is `stratachatus` `5a992c908851` (0.5.62), built with `cargo build --release --locked` and installed at `/usr/local/bin/chatus`; SHA-256 `36b8ad5b8cb8df96a593df12be864de10550eb5b934afbeda1abef7005dfcf63`; previous binary backup `/usr/local/bin/chatus.bak-before-5a992c9`. `defer_mcp = false` was absent from `~/.config/chatus/config.toml`; the config parsed successfully. The SCM-1 task soak from the previous deployment passed; see `bench/runs/seamless-midtask-20261216/summary.json`.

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
