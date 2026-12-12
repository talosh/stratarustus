# STATUS — 2026-12-12 (final Q6 campaign Q6F, Pascal research Q6R)

## Where things are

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

- **Vision (V1, branch `vision`, [docs/VISION.md](docs/VISION.md)).** Pictures through upstream's own path: the frontend and `strata-vision` (CUDA, mmproj-BF16) unchanged, `GENI` + M-RoPE + picture rows in the engine.
  - Text bitwise unchanged (475 protocol lines vs 0da87d9); acceptance 10/10; MTP on = off; 7/10 token-identical to upstream's engine on the same GENI lines, the rest same content.
  - ikuri's MCP `vision_frame` returns the webcam frame as a picture and chatus forwards tool pictures, so the model looks when it wants.

## Open owner decisions

- **Production cutover.** `strata-wm --serve` replacing upstream Strata on :8080, and a unit to run it, which would also put the embedder on :8095. Not done: services are the owner's.
- **llama-embed.service is masked** (owner, 2026-12-11). Until a `strata-wm --serve` unit runs, nothing answers on :8095. The rollback is to unmask and start `llama-embed.service`.

## Blockers

- None for development. GPU work needs both cards free: production (`llama-ctl status`) has been off throughout this campaign.
