# Q6 deployment and rollback (q6-rc2 in production)

**Production runs q6-rc2 with embeddings since 2026-12-13** (owner-approved cutover). It replaces nothing: the previous profiles and the upstream installation are untouched and stay available as rollback. Changes to services, units and the host's control scripts remain the owner's decision; nothing in this repository installs or changes them by itself. Qualification: [Q6_RC2_PROPOSAL.md](Q6_RC2_PROPOSAL.md) (RC2) and [Q6_PRODUCTION_QUALIFICATION.md](Q6_PRODUCTION_QUALIFICATION.md) (RC1). Host paths are placeholders; `$PROD_RC2` is the install directory.

- **2026-12-16 (owner-directed): seamless engine installed; active `rc2-96k` uses l03d5 + split x2 + KV auto.** Binary from `/mnt/StorageMedia/dev/stratarustus-seamless`, `origin/seamless` commit `b07f008a9aad8e563ebaf72028b29179e64d6074`, SHA-256 `16efab7f2a4fcdb2f3f43ac650c282c6cc2950c82c9eb899fb7dd4910730b4da`; `tools/check_isa.sh` reported 0 VEX/EVEX. Active `rc2-96k` has `WM_MTP_DEPTH=5 WM_SPEC_LENIENT=0.3 WM_ACT=x2f WM_ACT_PREFILL=x2 WM_KV_STORAGE=auto`; inactive 112K/128K configs retain l03d4 int8. All profiles use `WM_BG_MIN_FREE_MB=492 WM_BG_MTP=1` and `STRATA_SEAMLESS=opt-in`. On these 16 GB P5000s the engine's auto fit check pages KV past 64K unless the complete KV and 4 GiB reserve fit; the engine documents that this model does not fit resident on 16 GB cards. The installed `terminal/serve/server.py` includes the compatible seamless integration; feed-only patch hunk omitted because this server version has no `/v1/feed` route. After restart `/health` returned loaded true and seamless opt-in; the engine process environment confirmed auto. `llama-ctl status` still shows “KV resident” from a hardcoded profile description, not the active config. Before the restart the service logged a seamless background job completing a rebuild from 59,068 to about 14,895 tokens in 182.1 s. No post-change generation or speed/quality run has been done. Chatus 0.5.56 may need restart to re-probe health and send the seamless header. Backups: `retired/strata-wm.before-seamless-20261216`, `VERSION.before-seamless-20261216`, `terminal/serve/server.py.bak-before-seamless-20261216`, `serve/strata-rc2-96k.json.bak-20261216-before-kv-auto`, `VERSION.bak-20261216-before-kv-auto`, and earlier config backup `serve/strata-rc2-96k.json.bak-20261216-before-l03d5-x2`. To roll back KV storage, restore the before-auto backups and restart `rc2-96k`; to roll back active l03d5/x2 settings, restore the before-l03d5-x2 backups; to roll back the seamless install, restore the earlier seamless backups and select `rc2-96k` with `llama-ctl`.

## What is deployed

- **2026-12-16 (owner-directed): l03d4 selected for production.** Engine built from `p5k-prec` plus the T043 lenient-sampling change at commit `1ffa543` (SHA-256 `ce78467a528d1d6826b90c83d22f43ed7ab52458e9c48fc3dd03eac38419ca5b`; `tools/check_isa.sh`: 0 VEX/EVEX). All three profiles set `WM_MTP_DEPTH=4 WM_SPEC_LENIENT=0.3`; `WM_ACT` and `WM_ACT_PREFILL` are unset (int8 activations). `rc2-96k` is active with resident KV. API smoke: HTTP 200, 37 completion tokens; engine log confirms lenient 0.3, 31 draft positions, one accepted only by the rule, distortion 0.0468 per token. Previous binary and configs are backed up as `retired/strata-wm.before-l03d4-20261216` and `serve/strata-rc2-*.json.bak-20261216-before-l03d4`. Rollback: restore those files and select `rc2-96k`. Selection evidence: the 96K auto benchmark in `/mnt/StorageMedia/dev/stratarustus-seamless/bench/runs/sc/speed/auto96k/` (l03d4 125.8 t/s geomean; math 59/60, think 7/16, needle 58/60, JSON 30/30). The x2f/split comparison was 122.0 t/s with math 59/60, think 6/16, needle 58/60, JSON 30/30. Production smoke validates wiring; the production profile uses resident KV, so the auto benchmark is evidence for selection, not a same-config production speed claim. Full deployment qualification remains pending.
- **2026-12-15 11:33 (owner-directed): split trial rolled back, checkpoint ring installed.** Engine 7749453 (branch p5k-prec; Q6F-I2: two checkpoints per prompt, a ring of 24 thinned by age) with int8 activations (the two `WM_ACT` keys removed from all three profiles; configs before: `serve/*.json.bak-20261215`, binary before: `retired/strata-wm.p5k-prec-8fb04bc6`). Smoke: chat, restore, embeddings, health; decode ~85-88 t/s (600 tokens in ~7.2 s, sampled), against ~74 t/s in split mode; a cold 16K prompt 12.9 s (split 14.7 s). The deployment qualification and PP-18 remain not run. The next bullet describes the trial as it was.
- **Overnight trial 2026-12-14 22:48 to 2026-12-15 11:09 (owner-directed): split activation mode.** Engine `p5k-prec` 7e7cbdc (binary sha256 `8fb04bc6b644aafb…`, ISA 0 VEX/EVEX); all three profile configs add `WM_ACT=x2f WM_ACT_PREFILL=x2` (EXPERIMENTS PP-15; docs/P5000_ACTIVATION_PRECISION.md). Installed at the owner's request **without** the deployment qualification (`bench/prec/ppdeploy.sh`: int8 bytes vs production, x2f / split bytes vs the measured binary) or PP-18 (MTP acceptance over many prompts); both are still to run. Smoke test on production: auth 401 / 200, two-turn chat (resume path), embeddings, 76,479-token prompt TTFT 69.9 s, ~74 t/s decode, needle found, lowest free VRAM 136 / 152 MiB (int8 at 94K: 182 / 166), no errors. **Rollback**: copy `retired/strata-wm.p5k-s2-4186337c` to `bin/strata-wm`, restore `serve/strata-rc2-*.json.bak-20261214` and `retired/VERSION.p5k-s2`, then `sudo llama-ctl use rc2-96k`. Removing the two `WM_ACT` keys alone gives int8 behaviour on the new binary.
- **Front-end fix since 2026-12-14 23:52 (owner-approved):** `patches/upstream/0002-serve-optional-string-args.patch` applied to `terminal/` (an optional string parameter, `anyOf [string, null]`, kept its numeric-looking text as text instead of being sent as a JSON number). Checked: the patch applies to the pristine pin; production's `frontend.py` equals the tested file; every `serve/test_*.py` file has the same outcome as on the pristine pin (10 files fail identically on both, none about tool arguments: missing `app/` and `engine/` files outside `terminal/`, `.strata` Compact-tier flags, Windows reservation, two pytest-only files; `test_server` 460/460 on both, run alone); live API tool calls with `limit_price: str | None` returned `"44980"`, `"2450.0"`, `"180"` as strings and integer quantities (8/8). Rollback: copy `retired/frontend.py.3f72fa28` to `terminal/serve/frontend.py` and `sudo llama-ctl restart rc2-96k`.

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
