# HANDOVER

How to pick up this work cold. Read `AGENTS.md` first.

## One tree, two machines (since 2026-12-23)

- `seamless` (P5000 machine) and `seamless-rtx` (RTX 6000 machine) hold **the same commit**. Work on either, then fast-forward the other. There is no NVLink branch.
- What differs is chosen when the engine starts, never by branch: `after_pascal()` / `cu::turing` / `kernels/cc.cuh` read the card's compute capability.

| | Pascal (P5000) | Turing (RTX 6000, sm_70+) | Override |
|---|---|---|---|
| prompt kernels | DP4A | tensor cores | `WM_TC=0` |
| exchange between the cards | pinned host memory | peer writes over NVLink, where the link exists | `WM_NVLINK=0` |
| background jobs | 8-row windows, chunk 128 | 512-row slices with carry and ramp | `WM_BG_WIN_ROWS`, `WM_BG_CHUNK`, `WM_BG_CARRY`, `WM_BG_RAMP` |
| memory behaviour | tight | roomy; tight on cards up to 20 GiB | `WM_TIGHT` |
| background KV | paged | auto | `WM_BG_KV` |
| background generation with drafts | off; production here sets 1 (UP5K-2) | on | `WM_BG_SPEC` |
| draft acceptance of sampled replies | exact | engine default 0.3, which is lossy (owner's decision for this line); production's config sets 0 = exact | `WM_SPEC_LENIENT` |

- `WM_CC=61` runs the Pascal path on an RTX card (needs a build with both architectures, the default). It checks tokens, not speed or 16 GB memory.
- On both cards since the merge, new on the P5000: T028, up to 40 new tokens of a resumed prompt go through decode's windows (faster first token, not bitwise with the
  prompt pass; accuracy checked against the reference). Also T036, drafts drawn from the drafter's
  distribution from temperature 0.95 on (same distribution, other text per seed). `WM_SHORT_ROWS=0 WM_TAIL_WIN=0 WM_SPEC_SAMPLE=0` gives the old P5000 engine's tokens. Production here sets the first two (UP5K-6).
- After an engine change: `bench/serve/engine_ab.py` against the last production binary, once plain and once with `WM_CC=61`; both must say IDENTICAL.
- Server: `crates/strata-api` on both (`docs/RUST_SERVER.md`), switched on by `tools/serve/cutover.sh`. P5000 deployment: `docs/prompts/p5000-unified.md`.
- Not merged, on purpose: `p40*` (one-card Tesla P40 work), `rtx6000-t1` (unvalidated Q8 at file precision), and starting points replaced since
  (`production-rust-api`, `preprod-fixes`, `rtx6000`, `rc3-p5k-merge`).

## 144K staging and the SC144 runs (2026-12-20)

- Staging copy of the production install, outside Git: `/mnt/StorageMedia/agent/stg144/` (production's server and a copied
  binary, 147,456 on :8097, embeddings :8098, no API key, its own HOME and seamless records). `stgrun2.sh NAME HOURS <soak args>`
  or `stgrun2.sh NAME 0 --cmd <command>` does a whole run under the GPU lock (start, run, stop, logs into
  `bench/runs/sc144/NAME/raw/`, `bench/serve/sc144_analyse.py`). It needs production off (`sudo llama-ctl use off`).
  Never edit a run script while it runs (bash reads it as it goes): copy it.
- Soak like the owner's agent: `seamless_soak.py --task --think --chunk-chars 2500 --pause 8` (~60 tokens/s growth, thoughts sent
  back). The default task soak grows ~300 tokens/s, faster than a background read at share 0.25 can follow.
- Production re-reads: `grep -o -- '-> [a-z]*' serve/logs/engine.log | sort | uniq -c`; `-> fresh` with a large `common` is a re-read
  a checkpoint or adoption should have saved.

## Production (q6-rc2 with embeddings, since 2026-12-13)

- Latest update (2026-12-16): production `terminal/serve/` has seamless oversize-history support from `stratarustus` `7a91377`; `/health` reports both `seamless_wait: true` and `seamless_oversize: true`. ChatUS `main` is `5a992c9` / 0.5.62 at `/usr/local/bin/chatus`. Backups: `serve/{server.py,seamless.py,seamless_memory.md}.bak-before-7a91377` and `/usr/local/bin/chatus.bak-before-5a992c9`. `defer_mcp = false` was absent from ChatUS config.
- Release `q6-rc2` (tag; `main` = rc2-gen) serves :8080, and its embedding service serves :8095 for llama-chat. Everything about it is in docs/Q6_DEPLOYMENT.md.
- `sudo llama-ctl use rc2-96k | rc2-112k | rc2-128k` (default `rc2-96k`; aliases `rc2`, `96k`, `112k`, `128k`). Units `strata-rc2@<ctx>.service`; install `$PROD_RC2` (bin, terminal, `run-rc2.sh`, `serve/strata-rc2-<ctx>.json`, `serve/embed-models/`, `serve/logs/engine.log`).
- Change a profile's settings in its `serve/strata-rc2-<ctx>.json` (`args`, `env`), then `sudo llama-ctl restart`. Restarts take about 40–50 s and interrupt production: only with the owner's OK.
- Repo templates for the install: `config/serve/strata-rc2@.service.template`, `config/serve/run-rc2.sh.template`, `config/serve/strata-wm-q6.json.template`.
- Rollback: `sudo llama-ctl use qwen4-q6-2x` (the previous upstream profile; no embeddings, `llama-embed.service` is masked).

## Machine and access

- Host-specific paths are written as placeholders (`$REPO`, `$STRATA_DATA`, `$PROD_0229`, `$WORK`, ...); their values on this host are in `local/HOST_PATHS.md` (gitignored, not in the public repo). The repo is at `$REPO`; origin is `git@github.com:talosh/stratarustus.git` (SSH key already authorised).
- Privileged commands: only for things the owner has approved (AGENTS.md rules 4–5).
- CUDA 12.9 is at `/usr/local/cuda-12.9`. Rust 1.99 is on PATH.

## Model files (never copy them into the repo)

| What | Path |
|---|---|
| All Qwen4 downloads + prepared trunk views | `$SSD_DATA/models/qwen4-35b-a3b/` |
| Packs (tokenizer, pack metadata) | `$SSD_DATA/packs/qwen4-35b-a3b-ud-q{4,5,6,8}_k_xl/` |
| MTP runtime for GGUF path (+ `draft_vocab.bin` = English vocab) | `…/models/qwen4-35b-a3b/mtp-rt/` |
| Expert profile | `…/models/qwen4-35b-a3b/expert-profile-40x256.bin` |
| Q6 copy on system SSD (used by production) | `$STRATA_DATA/` |

Upstream's preparation step (`setup.sh`) builds the trunk views (`trunk40-*.gguf`) from Unsloth shard 1. Shard 2 carries the PLE table and is passed to the engine as `--ple-gguf`.

## Running the reference engine

- Working 2x arguments: `$PROD_0229/terminal/strata-qwen4-q6-2x.json` (production config). Read it; don't edit it.
- The sweep harness `$SWEEP/bin/run_arm.sh` serves on :8090 and runs `bench.py`. Reuse it read-only or copy the parts you need into `bench/`.
- The `.strata` host is single-GPU (`--device`). For Ultra arguments see `$SWEEP/cfg/q4/ultra-1x.json`.

## GPU etiquette

- `llama-ctl status` shows production. Every rc2 profile (and `qwen4-q6-2x`) holds **both** cards on :8080; the rc2 profiles also serve embeddings on :8095.
- `trainctl` runs training jobs. It evicts the LLM when it needs VRAM.
- Benchmarks need both cards free: production off (`llama-ctl use off`), which also stops embeddings. Only do that with the owner's OK for the session (STATUS.md records whether you have it), and switch back to `rc2-96k` afterwards.

## API server (A2)

- Upstream `serve/server.py` from the pinned clone drives `strata-wm --serve` on 127.0.0.1:8097. Usage: `tools/serve.sh start|stop|status|run CMD`, with `--mock` for no GPU.
- Host settings come from `$STRATA_WM_SERVE_DIR/serve.env`, outside Git (template: `config/serve/serve.env.template`). The run config is rendered from `config/serve/strata-wm-q6.json.template`. Set `EMBED_MODEL` there so staging serves embeddings like production (rendered as `--embed-model`; without it the engine logs `[embed] not started`).
- The server holds the GPU lock from start to stop. Never leave it running idle.
- Smoke: `bench/serve/api_smoke.sh`. Speed: `tools/serve.sh run python3 bench/serve/api_bench.py --out bench/runs/<id>`.
- Engine log: one `[serve] GEN ... -> resume|fresh` line per request. `WM_SERVE_TRACE=ids` adds each request's ids.
- Status and open questions: `docs/mvp/API_STATUS.md`.

## Rust decode kernel benchmarks

- Set `WM_Q8_PLANES=1` on `strata-wm generate` or GPU `ref-forward` to use E035. The flag is read once at model load. The on-disk weights and their quantisation stay the same.
- After `cargo build --release`, run `python3 bench/m5/q8_planes.py "$MODEL_DIR" bench/runs/<fresh-run>` on the idle P5000s. It alternates layouts, records wall throughput and verifies every emitted ID stream. The short fixed prompt and 128-token generation make this a decode benchmark.

## Q6 MVP continuation

- The integrated 2K compatibility API passed the live smoke. The run records and raw traces are under
  `bench/runs/a2-q6-live-20261210/`. See the [dual-P5000 trials](docs/mvp/Q6_P5000_TRIALS.md) for the
  paired prefill command. Use the local staging configuration for the model and lock paths.
- A4-5 uses [prefix logit probes](CORRECTNESS.md#running). Use fresh prefix lengths 256, 257, 258,
  512, 513, 514 and 2016 from the fixed 2K fixture. Run both the 256-row chunk and `WM_PREFILL=window` at
  the same precision, without MTP. For the scalar comparison use the 202 IDs in the local
  `bench/oracle/out/l2-code1/seq.txt` and the matching `l2-code1-wmref` archive. Check its STAP input IDs
  against the sequence, probe prefix 202 on the two GPU paths and with `WM_ACT=f32`, and compare LOGS
  with `upstream/.venv/bin/python bench/oracle/kl.py`.
- A4-6 repeats the A4-4 prompt with MTP and `WM_PREFILL_CHUNK=512` to check fit and greedy parity.
  Capture VRAM on both devices. One sample answers the capacity question. A timing claim requires
  a separate paired run.

## Q6 final campaign (Q6F) tools

- Reports: [docs/Q6_FINAL_OPTIMISATION.md](docs/Q6_FINAL_OPTIMISATION.md) (speed) and [docs/Q6_PRODUCTION_QUALIFICATION.md](docs/Q6_PRODUCTION_QUALIFICATION.md) (gates).
- **Dev builds go to `target/q6f`** (`cargo build --release --offline --target-dir target/q6f`). `target/release` stays at the baseline binary while sweeps run from it. Do not rebuild a binary that a queued job will exec: flock execs the binary when it gets the lock, not when it is queued.
- Context sweep: `bench/ctx/sweep.sh <run dir> <max new> <arms> <fixtures...> [-- ENV=val]`.
  - `BIN=` selects the binary; `REPS=` sets interleaved reps; `CAP_<name>=` sets per-fixture capacity.
  - Fixtures come from `bench/ctx/make_fixture.py` (source-code needles) and live in a local directory outside Git.
  - Writes `rows.tsv`, plus `raw/` (ignored).
- Expert GEMM on real weights:
  - `WM_DUMP_MOE=<dir>` dumps one `moe_chunk` call.
  - `bench/kern/moe_bench.cu` replays it bitwise and times the stages. Build line is in its header.
  - `bench/kern/hwpeak.cu` measures the per-SM issue rates (HARDWARE.md).
  - Q6R research (Pascal operand delivery):
    - `bench/kern/hwpeak2.cu` measures shared, shuffle and global load patterns, latencies and mixed load:DP4A streams (HARDWARE.md). An optional argument filters the sections.
    - `MOE_R=1 moe_bench <dump> 1024 256` runs the research candidates in `bench/kern/moe_r.cuh`. Each is checked bitwise against production, and `check act/y vs dump` tests the production entry points.
    - `bench/kern/mmq_bench.cu` (+ `mmq_r.cuh`) does the same for the dense GEMM.
  - Routing traces:
    - `WM_DUMP_MOE_IDS=<file>` appends the routing of every routed-expert call (u32 call, u32 rows, then rows × 8 i32 ids).
    - `bench/kern/routes.py <files>` reports the arithmetic and weight-read share per expert bucket.
    - `WM_DUMP_MOE_CALL` takes a comma list (one `c<call>` subdirectory each).
- Serve tests:
  - `bench/serve/proto.py` is a line-protocol driver.
  - `ckpt_test.py`: checkpoint restore == cold.
  - `robust_test.py`: tiny prompts, STOP/resume, restore, seeded sampling.
- MTP: `bench/mtp/workloads.py` (chat workloads) and `bench/mtp/mtp_sweep.py`. The sweep uses per-request `mtp_depth=` / `mtp_min=` serve keys and checks every config against greedy.
- Serve checkpoints:
  - Taken at the last `<|im_start|>` of each prompt; at most 2 kept.
  - `WM_CKPT=0` disables them.
  - Log line `GEN ... -> restore P`.
- Bench environment: the scripts need `MD` (model dir), `TK` (tokenizer dir) and `GPU_LOCK` (lock file) from the environment; keep them in a local env file outside Git and source it.
- KV growth and demotion (C10/C10b): promoted KV is sized to occupancy + `WM_KV_GROW` (default 16384; falls back to + 1024 when tight). It grows at prefill entry and in decode, keeping `WM_KV_GROW_FLOOR` (default 32 MiB) free; when growth does not fit it demotes to paged KV (exact). `WM_KV_DEMOTE_AT=<pos>` forces a demotion (test hook). `WM_MEM_LOG=1` logs promotion, growth and demotion. Promotion and growth take the largest headroom that fits (+16K, 8K, 4K, 2K, 1K; Q6F-Q2). The QSA compressed keys are sized and grown the same way (Q6F-Q1); `WM_QSA_FULL=1` sizes them to the context ceiling as before.
- Numerical qualification: `strata-wm ref-forward --score-tail K` (teacher-forced decode rows after a chunked prefill) and `bench/qual/kl_ctx.sh` (configs vs exact mode).
- API and staging: `bench/serve/api_smoke.sh`, `agent_test.py` (repository tool-use tasks, `--sampled`), `soak.py` (mixed load + embedding loop), `embed_qual.py`; all run through `tools/serve.sh run` on the staging port. Deployment and rollback: docs/Q6_DEPLOYMENT.md.

## Engine switches (all read once at load)

- Q6 two-card prefill uses up to 256 rows per chunk when the model layout supports it. `WM_PREFILL=window` selects E066. `WM_ACT=f32|x2|x3` and nonplanar layouts use windows to preserve their arithmetic and layout. Larger `WM_PREFILL_CHUNK` values are experimental.
- Q6R kernels (bitwise; default on):
  - `WM_MOE_R=0` restores the tiled expert kernels (Q6R-3/4 pipelined gate_up `moe_q6pf_k`, expert-major down `moe_q6em_k`).
  - `WM_MMQ_R8=0` restores the 4 × 4 dense tile (Q6R-5 `mmq_r8_k`).
  - The Q6R-2 transposed expert tile has no switch.
- q6-rc2 (engine source rc2-gen d7a9eb0) is in production since 2026-12-13; proposal and qualification in docs/Q6_RC2_PROPOSAL.md. Frozen binary `target/rc2-d7a9eb0/strata-wm` (local) = the installed one.
- RC2 generation research (branch `rc2-gen` = `main` = tag `q6-rc2`, docs/Q6_GENERATION_RESEARCH.md; default on, `=0` reverts each; set in a profile config's `env` to revert in production):
  - `WM_MTP_KVONLY=0` reverts (RC2-G1): the drafter's catch-up rows stop after their K/V write (bitwise).
  - `WM_WIN_ROWK=0` reverts (RC2-G3): T-row route / inject / gated-add and the T-row shared-expert SwiGLU in verify windows (bitwise).
  - `WM_WIN_XINJ=0` reverts (RC2-G3b): window exchanges fused with the inject (bitwise).
  - `WM_ATTN_LAT=0` reverts (RC2-G4): load-ahead sparse-attention selection kernels at small t (bitwise).
  - `WM_ATTN_HG=0` reverts (RC2-G7): sparse-attention PV with the heads of one kv head per CTA, each V load feeding all of them (bitwise). Bench: `bench/kern/attn_bench.cu`.
  - `WM_WIN_POSTWAIT=xdev` reverts (RC2-G12): after a two-card graph launch, card 1 waits on a card-1 event recorded inside the graph instead of on card 0's post-launch event (bitwise; a cross-card wait pending for a whole window slowed every exchange).
  - `WM_MTP_HEAD_SPLIT=0` reverts (RC2-G13): card 1 computes the logits of draft rows 22001..40002 (a 37 MiB copy) beside card 0's; the host combines argmax and softmax sums. Value = card 1's share of the shared rows (default 0.45). Drafts identical in depth / acceptance; output exact by verification.
  - `WM_PIN_READ=0` reverts (RC2-G14): window argmax rows and the drafter head's result come back by async copies into pinned memory (bitwise).
  - `WM_TOK_STAGE=0` reverts (RC2-G11): single-token uploads staged in pinned memory with async copies and the device-side 4-stream expansion; argmax shards through pinned memory (bitwise).
  - Opt-in: `WM_MV_SMEM=1` (RC2-G8): window router matvec with the T rows in shared memory for T 3-5 (bitwise, about +0.2%).
  - `WM_GPU_TOPK=0` reverts (RC2-G2, serve): sampling, penalties, negative bias and greedy-with-edits through an exact device top-k per vocabulary shard (seeded ids identical); logprob requests keep the host path.
  - Diagnostics: `WM_SPEC_TRACE=<file>` (generate: per window rows, accepted, window ms, drafter catch-up / chain ms), `WM_SERVE_PROF=1` (serve: sampled decode split into forward + download, host sampling, drafter).
  - L0: `cargo test -p wm-cuda --test topk` (WM_GPU_TESTS=1); serve unit test `top_dist_matches_dist`.
- `WM_WIN_PREFILL=0` reverts E066 (prompt fed as windows without the head, bitwise; TTFT −44–47%); `WM_PREFILL_T=n` (1..8, default 8, E067) sets the rows per prefill window.
- `WM_PLE_T=0` reverts E068 (batched PLE projections in windows); `WM_ATTN_ROWS=0` reverts E070 (window attention in one launch per layer).
- `WM_ATTN_SCORE8=0` reverts E071 (attention scores by a shared-K kernel; −7% decode at 2k context).
- `WM_SPEC=lookup WM_SPEC_NGRAM=3` (opt-in, E076): exact prompt-lookup speculation, greedy output identical; +1.4% / +11% / +2.9% emitted t/s on code / JSON / prose.
- **MTP speculation is the default with `--tp` (E083)** when `<model dir>/mtp-rt` exists; `WM_SPEC=off` gives plain greedy decoding (A/B plain arms must set it). Settings `WM_MTP_DEPTH=3 WM_MTP_MIN=0.8` (E078–E080; the cut moved 0.5 → 0.8 in Q6F-D2: +4.3% geomean over 8 chat workloads, 4 reps, ids unchanged; per request: serve keys `mtp_depth=` / `mtp_min=`): exact speculation with the model's MTP block as the drafter (card 0, about +1 GiB; needs window prefill). Greedy output identical to plain decoding on the L4 prompts. Emitted t/s with the defaults (depth 3, chain cut when the product of draft probabilities < `WM_MTP_MIN`, 0.5 at the time, E080) and E084–E087: code 115.1, JSON 119.0, prose 108.2 (plain 76.8 / 74.9 / 75.9); TTFT +4–5% (the drafter fills its cache from every prompt row). `WM_MTP_ROWS=0` runs drafter rows one at a time (E079 revert).
- `WM_WIN_GRAPH=0` reverts T004 (branch `rtx6000`): with `WM_GRAPH=1`, verify / prefill windows and GDN bank commits replay as two-card CUDA graphs (bank commit by device copy instead of pointer swap). Bitwise; +15% emitted t/s with MTP on 2x RTX 6000.
- Window path (E084–E087, all bitwise and default): `WM_WIN_STAGE=0` (synchronous window prep), `WM_Q8T_SMEM=0` (old T-row planar matvec), `WM_GR_PRE=0` (no GatedResidual prepasses); `WM_MTP_SIDE=1` (opt-in, slower: drafter prompt passes on a side stream).
- `WM_DUMP_H=<file>` (study hook, E077): append the trunk's final residual streams (f32 [8192]) of every single-token forward; `strata-wm mtp-accept` measures drafter acceptance offline from such a dump on the CPU.
- `WM_ADD_INJECT=0` reverts E061 (exchange add fused with the hyper-connection inject; default on, bit-identical).
- `--gpus 0,1 --tp` (generate / ref-forward): H2, every layer over both cards (E039). Without `--tp`: layer split at `--split 21`.
- `WM_Q8_PLANES=1`: E035 / E038. `WM_PROMPT_SKIP_HEAD=0`, `WM_GR_PLANES=0`, `WM_GDN_PACK=0`, `WM_ATTN_PACK=0`, `WM_GPU_ARGMAX=0`: revert E047 / E048 / E049 / E052 / E050 (default on since E053; packing needs `WM_Q8_PLANES=1`). `WM_AR_DIRECT=1`: E051 direct slot writes (rejected, slower). `WM_Q6_PAD=0`: disable E041 padded experts (H2; default on since E044). `WM_ROUTE_BLOCK=1` / `WM_MERGE_ROUTER=0`: pre-E044 routing kernel / separate shared-expert gate. `WM_AR_MAPPED=0`: copy-based exchange instead of the default mapped one (E040). `WM_GRAPH=1`: replay each H2 token as one two-card CUDA graph (E043; taps off). `WM_LEGACY_STREAM=1`: wrappers on the legacy default stream (pre-E043).
- Current best decode: `WM_Q8_PLANES=1 WM_GRAPH=1 strata-wm generate --gpus 0,1 --tp ...` ≈ 76.0 emitted t/s (13.16 ms/token, E053). Paired A/B harness: `bench/m5/ab.py`.

## P5000 activation precision (PP campaign, branch `p5k-prec`; docs/P5000_ACTIVATION_PRECISION.md)

- Modes: `WM_ACT=x2f` (fixed plane-2 scale), `WM_ACT=x2` (adaptive). Reverts: `WM_X2_GEMM=two` (x2: X2P-3 two GEMMs
  + window GR), `WM_X2F_SW=0` (x2f SwiGLU on one chain). `WM_X2_ONLY=<families>` restricts the two-plane set.
- Diagnostics: `WM_PREC_TRACE=1` (every activation-mode decision: function, weight tag, card, planes, scale mode;
  untouched tagged weights at exit), `WM_PREC_STRICT=1` (abort on a one-plane trunk weight),
  `WM_ROUTE_REPLAY=<routing.txt>` (force a reference run's experts; eager decode only, e.g. `ref-forward` with taps;
  reports overridden choices), CPU emulation `WM_REF_QACT` + `WM_REF_QMODE=x2a|x2f|x2s`, `WM_REF_QSTAT=1`.
- Drivers in `bench/prec/`: `ppreplay.sh` (flips + replay KL), `pp7.sh` (gates), `ppspeed3.sh` / `ppspeed6.sh` (int8 / x2f / x2 or
  split speed rotations), `ppprof.sh` (nsys decode kernel profile). KL tables: `upstream/.venv/bin/python
  bench/qual/kl_table.py <dir> exact <configs> <fixtures...> --per-fixture`. Task quality: `bench/qual/tasks.py`
  (items outside Git in /mnt/StorageMedia/agent/pp-tasks).
- L0: `WM_GPU_TESTS=1 cargo test --release -p wm-cuda --test x2f --test x2a` (one binary per mode: the mode is read
  once per process; without `WM_GPU_TESTS=1` they pass as skipped in 0 s).
- Phase split: `WM_ACT=x2f WM_ACT_PREFILL=x2` (PP-15; a plane read in the wrong mode aborts the run). `WM_X2F_DP2=0`
  reverts PP-11's DP2A prompt GEMM.
- Route and weight tools (PP-12..17, docs/ERROR_LOCALISATION.md): `WM_ROUTE_DUMP=<file>` (binary route records),
  `WM_ROUTE_REPLAY` now needs the routing v2 header written by `ref-forward` (fixture hash, full coverage);
  `WM_DOWN_DONOR=<gguf>` + `WM_DOWN_DONOR_SET=<file>` (lines `L E`, `L *`, `*`: routed down rows from a Q8_0 / BF16
  donor, decode path only); `WM_Q6_PATCH=<file>` (Q6_K block overrides from `strata-wm q6-refit`, applied at load);
  `WM_CALIB_MOE=<file>` (per-expert-channel activation statistics), `WM_CALIB_TRACE=L:E:C`;
  `strata-wm expert-delta <base> <donor> <out>`. Replay, dump, donor and calibration force eager decode.
- References outside Git: `/mnt/StorageMedia/agent/pp-weights/{rw-q8-cpu,rb-bf16-cpu}/src-2k` (CPU Q8 / BF16,
  logits + routing + taps); BF16 GGUF `/mnt/StorageMedia/agent/models/Qwen4-35B-A3B-bf16-gguf/trunk40-BF16.gguf`.
- Analysis: `bench/prec/nll.py` (NLL, paired bootstrap), `tapcurve.py` (per-layer error), `speedsum.py`
  (rotation table), `bench/qual/kl_paired.py`.
- Chain GPU jobs on a `GPU_DONE` marker written right after the last GPU run, not on the driver's CPU analysis.
- Single-fixture KL of two-plane modes is dominated by router near-tie flips: compare flip counts and pooled KL.
- Build experiments into a fresh `--target-dir`: never rebuild a binary a queued run is using.

## Prompt-speed switches (PS campaign, branch `p5k-speed`)

- To do on the P5000: docs/prompts/p5000-speed.md. Other ideas (Pascal, RTX): docs/SPEED_BACKLOG.md.
- Switches (opt-in, read once): `WM_GR_UPC=8`, `WM_MMQ_DUAL=8` (at most 8 tokens per thread, chosen per launch; 104 / 106 / 108 force a
  width), `WM_MOE_DP2=1`, `WM_ROLL=1`; `WM_PS=1` = the first three, a switch set by name wins over it.
  `WM_ACT_PREFILL_TAIL=N` (PS-7) **changes the output**. With `WM_PF_TIME=1` the engine logs how often the new kernels ran.
- Code: `kernels/dual.cuh` (which shapes take the dual tile: `mmq_dual_for`, `DUAL_COST`), `kernels/expert2.cuh`.
- Benches: `bench/kern/ps_bench.cu` (verdict per mode), `bench/kern/icache.cu`, `bench/kern/sass_loops.py`.

## Loop check (PP-19 / PP-20)

- `bench/loop/make_fixtures.py` builds the fixtures with production's pack template and tokenizer (`upstream/.venv`, run with `python -I`):
  `loop-s` / `loop-8k` / `loop-32k` (the loop at three context lengths), `exit-s` and `loopexit-s` (the model ends its thinking: before
  the loop, and after 36 of its sentences). The `.json` sidecar lists the decision rows and the sampler; tokens are in Git, dumps are not.
- `bench/loop/run.sh <dumps> <results>`: both cards, `ref-forward --tp --score-tail` per fixture and setting, then `loop_odds.py
  --ref exact`. On the P5000 `bench/prec/ps.sh loops` (step 5 of docs/prompts/p5000-speed.md). One card, any engine:
  `ref-forward <out> --gpu 0 --no-taps --logits-from <think_start - 1>`; CPU reference: `wm-ref` with the same `--logits-from`.
- `loop_odds.py --per-sentence` prints the chance per loop sentence. `bench/loop/test_loop_odds.py` checks the sampler, the copy
  target and the verdicts on synthetic dumps (prints `ok`).

## Embeddings (strata-embed; served by the production engine on :8095)

- A standalone Cargo workspace like `crates/strata-api`, so `serde_json` stays alloc-only. Build: `WM_CUDA_ARCH=sm_61,sm_75 cargo build --offline --release --manifest-path crates/strata-embed/Cargo.toml --target-dir target/embed`; then `tools/check_isa.sh target/embed/release/strata-embed`.
- `strata-embed check --gpu 1` checks accuracy against the CPU reference; `bench` gives speed and VRAM; `serve --config crates/strata-embed/strata-embed.toml` runs the service. Test on a spare port (`--listen 127.0.0.1:18095`): `:8095` belongs to the production engine (rc2 profiles); `llama-embed.service` is masked.
- The process narrows `CUDA_VISIBLE_DEVICES` to `[device] gpu` itself, so inside the process the card is device 0. Messages and `/health` give the physical index.
- The binary links `libcudart.so.12` dynamically (like `strata-wm`), so the unit sets `LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64`.
- The kernels must keep 0-byte stack frames (check with `nvcc -Xptxas -v`): the context sets the stack limit to 0 (EM2).

## Pictures (V1)

See docs/VISION.md: reader build, the run config's `vision` section, the projector's source and hash, tests. The webcam's MJPG frames need the standard Huffman tables inserted before the reader sees them (ikuri `/frame` does it).

## NemoChonk (docs/NEMOCHONK.md)

- **On two P5000s (in service since 2026-12-29): [docs/NEMO_ON_P5000.md](docs/NEMO_ON_P5000.md)**: speeds, what differs without tensor cores, switches, tools (`bench/nemochonk/p5000/`).

- Build: `CARGO_TARGET_DIR=/nvme/strata-nemochonk/target WM_CUDA_ARCH=sm_75 cargo build --release --offline -p wm-engine --example nemo_run`. Kernel tests: `WM_GPU_TESTS=1 WM_GPU=0`, `--test nemo_kernels`.
- Runs need production off. `bench/nemochonk/run.sh ARGS` = `nemo_run` with chonk.py's four prompts and the drafter; `bench/nemochonk/stub16.sh LOG ARGS` = the same on true 16 GB cards.
- Speed comparisons: `bench/nemochonk/abba.sh 'ENV;ENV' ARGS`, summed up by `abba_sum.py LOG`; leave the machine alone meanwhile (a replay on 14 threads spoiled a run). `read16.sh 4096 --read 4096` = prompt speed, `readprof.sh NAME` = its profile (kernels, copies, idle gaps), `chain.py` = what each exchange waited for. `winprof.sh NAME` + `moe.py` = kernels and the CPU's time per MoE call; `sim_halves.py` = the replay behind NM34; `kl.sh` = quality.
- `WM_NVLINK=0`: as without the bridge. `WM_NEMO_BITS=12`: the file's matrices. `WM_NEMO_HEAD=1`: output layer in one pass. `WM_NEMO_FIRST` / `HL` / `GAIN`: what W1 counts in W2s, half-life in tokens, gain before a swap (6 / 256 / 3).
- Host-visible values from a kernel: no system fence per block (75 us a call here), and never trust a 16-byte store to arrive in one piece (NM34).
- `WM_NEMO_KEEP=/dev/shm/FILE` keeps the packed experts between runs (load 22 s instead of 98 s) and **holds 46 GiB of RAM: delete the file before production or upstream's engine starts.**
- **After a power-off:** everything needed is on `/nvme`; `/dev/shm` is empty, so the first run with `WM_NEMO_KEEP` loads in 98 s and writes the cache again. GPU fans are automatic again and the PSU fan's override (`/run/mp51-fan-psu-override`) is gone: for long loads `sudo python3 -I bench/nemochonk/fanhold.py 100 LOG` holds the GPU fans and logs the cards until stopped (ask the owner first). Before the first run check that all cards answer (`nvidia-smi`), 6 memory modules of 16 GB are seen, and `dmesg` has no Xid. `ktest.sh` = kernel tests.
- Server: `strata-wm --serve --no-embed --max-context N SHARD1 SHARD2 MTP` (drafter last); `WM_NEMO_USES=FILE` keeps the experts' use between runs. `python3 -I bench/nemochonk/serve_check.py` tests it in about a minute.
- **Two conversations in one window** (`Nemo::windows`, at most 8 rows, NM126): the server uses it while a job writes beside a reply (`WM_BG_JOINT=0`: never). `nemo_pair` compares it with separate windows, `joint_speed.py` measures both in the server.
- **Upstream's NemoChonk files** (`Ultra.strata`, `DMTP5.strata`) are on the hard disk since 2026-12-27 (`/mnt/hdd-archive/mistral-nemochonk`, dataset `hdd2t/archive`, outside the `/nvme` backup); links stand at the old paths. Copy them back to SSD before measuring upstream.
- **Before a commit to the engine:** `bin/fullcheck.sh NAME` (all of these one after the other) and in it `giveup.sh SERVER [THREADS]`: a request behind a background piece that was given up, alone and beside 24 busy threads; must end with CLEAN (UR5K-40). `nemo_run --agree` cannot see that fault.
- A kernel that finds a slot without an expert says so at once: "a card computed with a slot that holds no expert" (`k::NO_EXPERT`). The server logs every piece that is given up: job, tokens, place, blocks.
- API server: `bench/nemochonk/api.sh start [CONTEXT]` / `stop` (port 8099, own config and memory files). Build: in `crates/strata-api`, `CARGO_TARGET_DIR=/nvme/strata-nemochonk/target-api cargo build --release --offline`.
  Tests: `cargo test --release` there, `api_check.py URL` (20 requests, 25 s), `tok_corpus.py` (tokens against upstream's tokenizer; Qwen4 old / new), `off_check.py` (answers and memories without thinking), `bg_check.py`.
- `--uses FILE` is read at the start and overwritten at the end: copy a frozen file first when runs are to be compared.

## Gotchas

- `train-driver.service` keeps an old in-memory copy of `trainctl` until restarted. That copy once revived a removed LLM unit (2026-12-09). Since the RC2 cutover it does not know the rc2 profiles until the owner restarts it (training jobs then wait instead of evicting RC2).

- `pkill -f <pattern>` can match your own shell command line. Use PIDs, or bracket the pattern (`[s]trata`).
- The prebuilt upstream engines exit on this CPU (no AVX2). Use only `tools/upstream.sh build` outputs.
- Only one NUMA node is visible, so `numactl --membind` is meaningless here (HARDWARE.md).
- The cache SSD (`$SSD_DATA`'s volume) has about 54 GB free. Ask before downloading anything large.
