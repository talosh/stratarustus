# Two-machine plan: P5000 (main) and Quadro RTX 6000 (branch `rtx6000`)

Started 2026-12-10 (owner request). A second host of the same type (2x Westmere X5690, 125 GB RAM, PCIe 2.0 x16) has
**2x Quadro RTX 6000** (Turing, sm_75, 24 GB each = 48 GB, ~672 GB/s per card, 6 MB L2, INT8/FP16 tensor cores, no
BF16/TF32) and a fast local NVMe. The work runs in parallel: one Claude session per machine, the P5000 session leads.
The goal is one engine that supports both configurations; nothing on the P5000 path may change behaviour because of
the RTX 6000 work.

## What the RTX 6000 changes

| | 2x P5000 (main) | 2x RTX 6000 (`rtx6000`) |
|---|---|---|
| VRAM | 32 GB: Q6 resident; Q8 needs an expert spill to RAM | 48 GB: **Q6 and Q8 fully resident** (Q8 trunk 38.8 GB) |
| Bandwidth / card | ~288 GB/s | ~672 GB/s (decode ~2.3x if still bandwidth-bound) |
| FP32 | ~8.9 TFLOP/s | ~16.3 TFLOP/s (exact-activation mode cheaper) |
| Tensor cores | none | INT8 (IMMA), FP16 (HMMA, fp32 accumulate) |
| L2 | 2 MB | 6 MB |
| Host, link, CPU | same | same (PCIe 2.0, Westmere: SSE4.2, no AVX) |

## Split of work

**P5000 session (main, lead):**
1. E089 exact-activation mode (`WM_ACT=f32`): cut its cost (f32 shared-memory staging, GR staging), then the default
   decision with the owner.
2. R0 reference: the official BF16 checkpoint as a GGUF for wm-ref (`bench/ref/hf_bf16_gguf.py`), and the common
   quality suite (`bench/quality/`, below). Results are shared with the RTX 6000 branch.
3. Speed queue on P5000 (docs/NEXT_PLAN.md section 3): drafter over both cards, GR / router / PLE kernels, MTP retune.
4. Q8 on P5000: the spill policy (CPU-computed misses vs streamed experts), using the Q8 kernels from the branch.

**RTX 6000 session (branch `rtx6000`):**
- **T0 Bring-up and parity (Q6).** Build with `WM_CUDA_ARCH=sm_75`; run `window-test`, L5 (MTP == plain), KL against
  the wm-ref dumps in `/nvme/stratarustus-data/oracle` (`bench/oracle/kl.py`, `errors.py`), `WM_ACT=f32` too. Plain
  and MTP A/B (`bench/m5/ab.py`, 4 pairs). Record where Pascal-tuned kernels lose on Turing (nsys profile).
- **T1 Q8 fully resident.** The Q8 GGUF stores experts as Q8_0 and attention / GDN / shared expert / HC up as BF16.
  Add TP loading of Q8_0 experts and BF16 dense weights at file-native precision (no BF16->Q8 conversion), kernels for
  both, and verify against wm-ref on the Q8 file (wm-ref already reads Q8_0 and BF16) at L1-L4, then L5. This is the
  shared Q8 bring-up: the kernels and loader are portable and move to main; P5000 adds the spill on top.
- **T2 Turing tuning.** Re-tune occupancy / tiles for sm_75 where the profile says so, behind runtime dispatch by
  compute capability (P5000 kernels unchanged).
- **T3 Tensor cores for prompt windows (T >= 16) and verify windows.** (a) INT8 IMMA for the int8-activation mode
  (same rounding as DP4A: bit-for-bit comparable); (b) exact mode via FP16 hi/lo split: int8 weights are exact in
  FP16, x = x_hi + x_lo (two FP16 parts, ~22 mantissa bits, per-block scaling for range), two HMMA with fp32 accumulate;
  measure KL vs wm-ref (target: the f32 mode's 1e-12 class or a stated small cost). FP16-only activations are lossy
  (E088: KL 7.4e-4) and stay opt-in.
- **T1b Fast GPU reference.** With Q8 resident, the engine in `WM_ACT=f32` mode (E089: equals wm-ref to f32 rounding,
  KL 4e-13) is the fast reference for Q6 / Q8 files: long sequences in minutes instead of CPU hours. Cross-check it
  against wm-ref on a short sequence whenever the engine changes. R0 (the BF16 checkpoint, ~70 GB trunk, does not fit
  48 GB) stays on wm-ref (CPU) reading from the NVMe.
- **T4 Exact mode cost on Turing** (E089 on sm_75) and long-context / KV budget with 48 GB (feeds the context phase).

## Collaboration protocol

- **Branches.** `main` is the integration branch (P5000 defaults). The RTX 6000 session works on `rtx6000` only, never
  pushes to main, and merges `origin/main` into `rtx6000` at the start of every work block. The lead reviews
  `rtx6000` and merges portable pieces (loader, Q8 kernels, arch dispatch, tools) into main.
- **One codebase.** Architecture-specific kernels are chosen at runtime from the device's compute capability (with an
  env override); the P5000 path must stay bit-identical (window-test + ids on the 3 L4 prompts on P5000 before any
  merge). The build gains a fat binary (`sm_61` + `sm_75`) once the branch needs it in main.
- **Ledgers.** The branch keeps its own ledger `docs/rtx6000/EXPERIMENTS.md` with IDs `T001...` (same rules as
  EXPERIMENTS.md: register before running, one change, a revert switch, ABBA A/B with run packages under
  `bench/runs/t6k-*`, losses recorded). `docs/rtx6000/STATUS.md` is updated at every checkpoint and ends with
  `NEXT`, `BLOCKED`, `QUESTIONS FOR THE LEAD`.
- **Instructions** come from the lead as edits to this file / `docs/rtx6000/TASKS.md` on main plus a message to the
  session. Results come back as pushed commits on `rtx6000`.
- **Rules that apply on both machines:** AGENTS.md, CORRECTNESS.md (reference = wm-ref, exact math), OPTIMIZATION_TRIALS
  rules; accuracy first, lossy options opt-in; no changes to system services, drivers, clocks, power or fans; check
  `nvidia-smi` and `llama-ctl status` before GPU work and leave other users' sessions and services alone; the repo is
  public: no host names, IPs, user names or paths outside the repo in commits; no weights or large artefacts in Git.
- **Data on the RTX 6000 host:** `/nvme/stratarustus-data/models/qwen4-35b-a3b/` (Q6 + Q8 trunks, PLE shard, `mtp-rt`),
  `/nvme/stratarustus-data/oracle/` (wm-ref and upstream dumps for `l2-code1`), `/nvme/stratarustus-data/models/Qwen4-35B-A3B-bf16/`
(official BF16 safetensors, pinned revision; the R0 GGUF is built from it with `bench/ref/hf_bf16_gguf.py`). Repo clone: `/nvme/stratarustus`.

## Common quality suite (both machines)

`bench/quality/` (P5000 session builds it): fixed token sequences (code, prose, JSON, reasoning, multilingual; 2K
teacher-forced + 512-token continuations), reference logits from wm-ref on Q6 / Q8 files and on the BF16 checkpoint
(R0), and one command that prints the error table (`errors.py`) for any engine / mode. Every mode and quant on
either machine is reported against the same references.
