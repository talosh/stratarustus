# A3 brief: long context, QSA indexer (RTX 6000 host, branch `mvp-ctx`)

Lead: the main session (P5000 host, branch `main`), which is doing **A4 prompt reading** in parallel. You own **A3**
of `docs/MVP_PLAN.md`. Read `AGENTS.md`, `CORRECTNESS.md`, `docs/MVP_PLAN.md`, `docs/QWEN4_MATH.md` (attention) first.

## Why
Qwen4's full-attention layers use QSA: an indexer picks 512 groups of 4 tokens (2048 tokens) plus the open tail per
query. Up to 2048 + 3 keys this is dense attention, which the engine does today; it stops at `ATTN_MAX_CTX = 2048`.
The math reference is HF transformers `models/qwen4_moe/modeling_qwen4_moe.py`: `Qwen4MoeTextQSAIndexer`,
`prepare_compression_groups`, `select_compression_indices`, `select_topk_indices` (config: indexer_budget 2048,
indexer_compress_ratio 4, indexer_head_dim 128, indexer_n_heads 4, indexer_kv_heads 1).

## Rules
- Branch `mvp-ctx` (from `main`). Merge `origin/main` regularly (prefill work lands there). Push at checkpoints.
- **Portable**: every kernel must build and run on sm_61 (P5000) and sm_75; no tensor-core-only path in this work.
  Below 2048 + 3 keys the engine output stays **bitwise** unchanged (window-test, L4 ids, MTP == plain).
- Accuracy first: exact-math reference (wm-ref) first, engine second; KL vs wm-ref is the measure (CORRECTNESS.md).
- GPU commands under the host's existing `flock /nvme/stratarustus-data/gpu.lock`. Repo is public: no host details.
- Ledger IDs C001.. in `docs/mvp/CTX_EXPERIMENTS.md`; status in `docs/mvp/CTX_STATUS.md` (Done / NEXT / BLOCKED /
  QUESTIONS FOR THE LEAD). Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Tasks
1. **wm-ref indexer** (CPU, f64 dots like the rest of wm-ref): GGUF tensor names for `index_qk_proj` and the q / k
   norms (verify with `strata-wm inspect-model --tensors`; the BF16 converter `bench/ref/hf_bf16_gguf.py` maps them);
   compressed keys per group of 4 (mean of raw keys -> k norm -> RoPE at the group start position, M-RoPE as the
   attention RoPE); scores relu(q.k) summed over 4 heads / sqrt(128); top-512 complete groups (ties: lowest index,
   deterministic) + tail; sparse attention over the chosen tokens.
2. **Validate wm-ref against transformers** on the BF16 checkpoint (on NVMe: safetensors + BF16 GGUF built by
   `bench/ref/hf_bf16_gguf.py`) for one sequence of ~3-4K tokens: per-layer taps and logits at positions past 2K.
   Also check that the indexer selection sets match. transformers on CPU is slow: a short sequence is fine.
3. **Engine**: KV capacity from `--max-context` / a state option (no fixed 2048); compressed-key cache per attention
   layer (both cards, follow the TP split); batched scoring + top-k selection on the GPU (radix select over ctx/4
   groups; deterministic ties); sparse decode attention over an index list (split-K for long lists); windows (T <= 8
   verify rows) and rollback must keep working (compressed-key groups that straddle a rollback!).
4. **Interface for prefill (lead)**: expose device-side calls the chunked prefill can use for T up to 512 rows:
   `indexer_keys(chunk)` (append compressed keys), `qsa_select(rows) -> int32 [rows][2048+3]` (-1 padded), and an
   attention entry that takes that index list. Write the signatures in CTX_STATUS.md early so the lead can code
   against them; keep the KV layout as today unless you agree a change with the lead first.
5. **Memory**: f32 KV at 32K fits (~1.5 GB free per 16 GB card on the P5000s, 24 GB here); add f16 KV behind a switch
   for 64K+ and measure its KL vs wm-ref.
6. **Checks**: KL vs wm-ref at 4K and 16K (teacher-forced), window-test / rollback, MTP == plain, decode t/s at 2K /
   8K / 32K context (ABBA, `bench/runs/`), on sm_75 here and the lead re-checks on sm_61.
