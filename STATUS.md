# STATUS — 2026-12-16 (seamless exact/no-x2, KV auto production configuration)

## In production

- **2026-12-16: production runs seamless `rc2-96k` in exact mode, no x2, with `WM_KV_STORAGE=auto`**: engine commit `b07f008a9aad` from `origin/seamless`, binary SHA-256 `16efab7f2a4fcdb2f3f43ac650c282c6cc2950c82c9eb899fb7dd4910730b4da`; active profile has `WM_MTP_DEPTH=3`, `WM_SPEC_LENIENT` unset, `WM_ACT` / `WM_ACT_PREFILL` unset, `WM_KV_STORAGE=auto`, background settings `WM_BG_MIN_FREE_MB=492 WM_BG_MTP=1`, and `STRATA_SEAMLESS=opt-in`. Inactive 112K/128K configs remain l03d4 int8. On these 16 GB P5000s, the engine's auto fit check pages KV past 64K unless it can keep the complete KV and a 4 GiB reserve free; the engine code documents that this model does not fit resident on 16 GB cards. `/health` reports loaded and seamless opt-in; the engine process environment confirms the active settings. `llama-ctl status` still displays “KV resident” from its hardcoded profile description, not the active config. Post-restart smoke: authenticated chat HTTP 200, 14 completion tokens, 16.95 s. Backups and rollback are in [docs/Q6_DEPLOYMENT.md](docs/Q6_DEPLOYMENT.md).
- **2026-12-15 11:33: production ran engine 7749453 (p5k-prec + Q6F-I2 checkpoint ring) with int8 activations; the split trial was rolled back at the owner's direction (faster: ~85-88 vs ~74 t/s decode, cold 16K prompt 12.9 vs 14.7 s).** Q6F-I2 lets a client that drops a turn's reasoning rewind to the turn's start (EXPERIMENTS.md, `bench/serve/ckpt_ring_test.py`); restored vs cold differ by chunk-alignment noise on a 16K source document in every binary tried (`ckpt_test.py`, `robust_test.py` S6), as before this change.
- **Engine binary updated 2026-12-13 12:10 (owner-approved): branch `p5k-s2` db3b305** in the q6-rc2 install (same unit, profiles, config). It is rtx6000-s2 (two data-race fixes, T022; prompt work T016–T020) with T014 / T015b on for all architectures. Against RC2 on the P5000: bitwise (draft hash eb830047, ids equal 8K–96K, server turns equal), prompt 32K 1183 → 1281 t/s (+8.3%), decode unchanged, +2 MiB VRAM. Ledger S2P-1..4, runs `bench/runs/s2p*`; rollback in docs/Q6_DEPLOYMENT.md. The Turing-only switches (T008, T009, T012, T013) gave nothing on Pascal (S2P-3, S2P-4) and stay sm_70+.
- **q6-rc2 serves :8080 and embeddings on :8095 since 2026-12-13** (owner-approved cutover). Tag `q6-rc2` (engine source rc2-gen d7a9eb0); `main` = rc2-gen. Deployment, profiles and rollback: [docs/Q6_DEPLOYMENT.md](docs/Q6_DEPLOYMENT.md).
  - `llama-ctl` choices: **`rc2-96k`** (default; 98,304 context, KV fully resident), `rc2-112k` and `rc2-128k` (KV auto: paged during the prompt, promoted to resident when it fits). Units `strata-rc2@<ctx>.service`.
  - Embeddings: `bge-small-en-v1.5` inside the engine (EM6), the API llama-chat already uses; vectors match llama-chat's stored ones (cos 0.9998).
  - Measured on production at 96K with a 94K prompt: TTFT 83 s, decode 91–96 t/s; follow-up turn 0.3 s from the checkpoint; embeddings p50 10.7 ms during that prompt, 2.2 ms idle.
- **What RC2 brought ([docs/Q6_RC2_PROPOSAL.md](docs/Q6_RC2_PROPOSAL.md), [docs/Q6_GENERATION_RESEARCH.md](docs/Q6_GENERATION_RESEARCH.md)):** MTP decode +12% to +17% over q6-rc1 at 8K / 32K / 128K, greedy +1.3% to +1.7%, sampled MTP +11% to +15%; prefill unchanged. Output ids identical to RC1. Every change has a run-time switch.
- **RC2 qualification (shortened to about 1 h by the owner):** CUDA, workspace and ISA gates; sweep 8K / 32K / 128K plus 128K at the 262K ceiling; API smoke 18/18; agent tests 6/6 greedy and sampled; robustness resident and paged + promotion; checkpoint == cold (also with forced demotion). Not run: the 2 h soak (production testing instead), the full 512–252K sweep on the final build.

## Engine and earlier campaigns (Q6F, Q6R, RC1)

- **Engine.** Q6 (UD-Q6_K_XL) on both P5000s, every layer split over the two cards (H2), all weights resident.
  - Context to 262,144: f16 KV, host-backed paged KV past 64K, promoted to resident after the prompt when it fits (to about 128K), sized to occupancy so the 256K ceiling costs no decode speed (C10).
  - MTP drafter is the default decode path (exact greedy).
  - Embedding service for llama-chat runs inside `strata-wm --serve` on 127.0.0.1:8095.
  - Reports: [docs/CONTEXT_256K.md](docs/CONTEXT_256K.md) (previous campaign), [docs/Q6_FINAL_OPTIMISATION.md](docs/Q6_FINAL_OPTIMISATION.md) (this campaign) and [docs/Q6_PRODUCTION_QUALIFICATION.md](docs/Q6_PRODUCTION_QUALIFICATION.md) (release gates).
- **Baseline at 364f0bc** (`bench/runs/q6f-base-364f0bc`, source-code needle fixtures, 400 new tokens):
  - prefill 1,012 t/s at 2K, 1,040 at 8K–32K, 1,003 at 64K, 981 at 96K and 957 at 128K;
  - plain greedy decode 69.7 t/s at 8K and 66.3 at 128K;
  - MTP decode varies with the text: 77–113 t/s.
- **Final, main 7fd1479** (`bench/runs/q6r-final-7fd1479`, same method):
  - prefill 1,113 t/s at 2K, 1,173–1,187 at 8K–48K, 1,142 at 64K, 1,110 at 96K, 1,079 at 128K, 1,019 at 192K and 967 at 252K: +11% to +16% at every size, bitwise;
  - decode unchanged (greedy 69.7 at 8K, 66.2 at 128K);
  - MTP and greedy id streams identical at every size.
- **New this campaign:**
  - **Pascal operand-delivery research (Q6R, [docs/Q6R_PASCAL_RESEARCH.md](docs/Q6R_PASCAL_RESEARCH.md)).**
    - The routed-expert GEMM's activation tile was a 2-way shared-memory bank conflict; the tile is now transposed.
    - gate_up is register-pipelined and down is expert-major; dense projections use 8 rows per thread.
    - All bitwise: production logits are byte-identical to the previous main (e06c1c6).
    - Routed-expert time −32% and 64K prefill +14%.
    - Rejected, with measurements: SHFL register caches, `__ldg` bypass, per-bucket dispatch, CTA sizes 128 and 512.
  - **Prompt-end checkpoints (Q6F-I1).** A chat turn that rewrites the previous assistant message no longer re-reads the conversation: at 98K, TTFT drops from 101 s to 0.43 s, with ids identical to a cold run.
  - **Serve robustness suite (`bench/serve/robust_test.py`).** It covers tiny prompts, STOP/resume, shorter or changed suffixes, checkpoint restore, STOP during decode and seeded sampling.
  - **Kernel study tools (`bench/kern/`).**
  - **Occupancy-sized KV promotion with growth and demotion (C10/C10b).** At the 256K ceiling, 128K decode is 66.2 greedy / 68.6 MTP t/s (was 58.3 / 62.1), 96K 67.3 / 77.0 (was 62.3 / 71.4); ids unchanged.
  - **MTP chain cut 0.5 → 0.8 (D2).** +4.3% geomean decode over 8 chat workloads, exact.
  - **Release candidate `q6-rc1` = main after the Q6R merge; qualified on the final build.**
    - Gates: [docs/Q6_PRODUCTION_QUALIFICATION.md](docs/Q6_PRODUCTION_QUALIFICATION.md).
    - API smoke 19/19 at the 256K ceiling; agent tool-use tasks 12/12, greedy and sampled.
    - Robustness S1–S6 pass, resident and paged + promotion.
    - 2 h staging soak: 873 requests, 0 errors, no restart; 3589 embeddings, 0 failures.
    - CUDA, workspace and ISA gates pass. KL vs exact mode to 128K is unchanged: logits byte-identical to the RC.
    - Deployment and rollback: [docs/Q6_DEPLOYMENT.md](docs/Q6_DEPLOYMENT.md).

## x2 activations for production (2026-12-13, branch `x2-prod`; EXPERIMENTS X2P-1..4)

- **Production runs int8** (`WM_ACT` unset); x2 is an opt-in, not deployed.
- **RC2 as built:** x2 prompts take 6.2x as long as int8 (window path), decode -5.8% (8K) / -8.2% (32K). 78% of the prompt gap is the window path, 22% the x2 arithmetic (X2P-1).
- **Built on `x2-prod` (default int8 byte-identical to RC2 at 8K):** chunked prefill under x2 (X2P-3) and the shared / split draft head under x2 (X2P-2). x2 prompts 2.34x int8 at 8K and 32K; decode -2.6% (8K), +2.0% (32K, outputs differ). KL vs exact 4.3e-3 (8K) / 8.7e-3 (32K) vs int8 1.31e-2 / 2.22e-2.
- **Remaining prompt cost:** the GatedResidual in 8-row window batches is 58% of it (X2P-3d). Next: two-plane GatedResidual chunk kernels (est. ~1.5x int8), then a fused two-plane dense GEMM (Q6F-B3).
- **x2 on one weight family only does not help** (X2P-4, `WM_X2_ONLY`): the gain needs every family. Leave-one-out untested.

## P5000 activation precision (2026-12-14, branch `p5k-prec`; EXPERIMENTS PP-0..PP-17; docs/P5000_ACTIVATION_PRECISION.md, docs/ERROR_LOCALISATION.md)

- **Production runs the split-mode trial since 2026-12-14 22:48** (owner-directed, overnight): engine 7e7cbdc with `WM_ACT=x2f WM_ACT_PREFILL=x2` in all three rc2 profiles, profile rc2-96k. Installed without the deployment qualification; rollback and smoke results in docs/Q6_DEPLOYMENT.md.
- **To do (in order)**: (1) review the trial: `serve/logs/engine.log` errors, VRAM, owner feedback; (2) with production off, `bench/prec/ppdeploy.sh` (int8 bytes vs production, x2f / split bytes vs prec11, window-test) for the installed binary; (3) PP-18 rerun `bench/prec/pp18.sh` + `pp18sum.py` (split vs x2f MTP acceptance, 20 prompts; interrupted after 15 int8 runs); (4) a 10-20K-token held-out NLL set; (5) Q4 weights with docs/ERROR_LOCALISATION.md; (6) rc2-112k / rc2-128k with split not yet started in production. (7) Owner decision: a `string | null` tool parameter written as Python `None` arrives as the text "None" (upstream and llama.cpp behaviour, unchanged by patch 0002). (8) Five upstream Qwen4 front-end tests fail at the pin (`.strata` Compact-tier `--vision` / `--parallel` flags, catalogue row, Windows reservation); not used by our GGUF profiles, unexamined.
- **Recommendations**: Fast int8 (default); Balanced `WM_ACT=x2f` (90% prefill, 98% greedy, 95-102% MTP, now with PP-11's bitwise DP2A prompt GEMM); Quality `WM_ACT=x2f WM_ACT_PREFILL=x2` (PP-15: KL -24% vs x2f, CI -34..-13%; 88% prefill; greedy = x2f; MTP parity unresolved: acceptance differs at 8K / 96K on 2-4 runs). Same switches at 128K (112K prompt resident with MTP, 16.1 GB peak per card).
- **Where the error lives** (PP-12..17): free-running KL is ~94% route-flip cascade; with the reference's routes forced Q6 is 1.34e-3 from Q8, int8 activations add +92%, x2f +0.0%. The Q6 weight error is spread over depth and tensors (routed downs: 5% of it at 5x the budget; layer-22 sink fix: no effect). No mode differs measurably on NLL (+-0.01 nats/token) or tasks. Method for Q4: docs/ERROR_LOCALISATION.md.
- **Rejected**: KV / QSA f32 (PP-13), routed-down donors within budget (PP-14), layer-22 refit (PP-16). Tools stay opt-in.
- **Next**: a 10-20K-token held-out NLL set; per-family weight attribution under replay if a higher-precision weight variant is wanted; MTP acceptance under split on more prompts.

## Open owner items

- **Restart `train-driver.service`** (its queue was empty at cutover). Until then the driver keeps its old copy of `trainctl`: a training job that needs RC2's VRAM waits instead of evicting RC2.
- **rc2-112k and rc2-128k have not run in production yet** (installed; the mode is the one qualified at those sizes). Check each with a long prompt when the GPUs are free.
- **Rollback has no embeddings.** `llama-ctl use qwen4-q6-2x` restores the previous upstream profile, but `llama-embed.service` is masked (since 2026-12-11), so :8095 would be silent unless it is unmasked.

## Blockers

- GPU development needs both cards, which production now holds. Experiments need the owner to switch the LLM off (`llama-ctl use off`) or a window agreed with them; staging (`tools/serve.sh`) refuses to start while a profile is active.
