# A3 status: long context, QSA indexer (branch `mvp-ctx`)

Brief: `docs/mvp/A3_CONTEXT_BRIEF.md`. Ledger: `docs/mvp/CTX_EXPERIMENTS.md` (C001..).

## Interface for the chunked prefill (A4, lead): signatures, planned and fixed

Everything lives in `wm-cuda` (device kernels behind the C ABI) with thin Rust wrappers, on the current device and
stream, graph-safe (positions in device memory). One `QsaDevState` per attention layer **per card**. Both cards run
the indexer redundantly on their bit-identical replicated input `x`, so the selections are identical with no exchange.
The KV layout stays as it is today: `AttnDevState.k/v` = `[pos][nkv][256]` f32 (only the capacity changes).

```rust
/// Per attention layer, per card. Capacity `max_ctx` tokens (a multiple of 4).
pub struct QsaDevState {
    pub raw: DeviceBuffer<f32>,  // ring [QSA_RING = 1024][128]: W_ik x per position (slot pos % 1024), before the norm
    pub comp: DeviceBuffer<f32>, // [max_ctx / 4][128]: compressed key per complete group (mean of 4 raw keys, k norm, RoPE at 4g)
    pub sel: DeviceBuffer<i32>,  // [max_rows][QSA_SEL = 2051]: selected token positions per row, ascending, -1 padded
    // scratch: indexer q [max_rows][4][128], group scores [max_rows][max_ctx / 4]
}
impl QsaDevState { pub fn new(max_ctx: usize, max_rows: usize) -> Result<Self>; }

/// Indexer weights of one layer (BF16 on the device, as in the GGUF; f32 accumulation).
pub struct QsaWeights { q: [512][2048] bf16, k: [128][2048] bf16, q_norm: [128] f32, k_norm: [128] f32 }

/// indexer_keys: for t rows (row j: x at x + j * x_stride, position pos[j]; rows are consecutive positions),
/// raw key of every row into the ring, then the compressed key of every group a row completes (pos % 4 == 3).
/// Rollback-safe: a re-run position rewrites its raw slot and (if it ends a group) the group's key.
/// Needs t + 3 <= QSA_RING.
pub fn qsa_keys(w: &QsaWeights, st: &mut QsaDevState, x: &DeviceBuffer<f32>, x_stride: usize,
                pos: &DeviceBuffer<i32>, t: usize) -> Result<()>;

/// qsa_select: for t rows (call after qsa_keys of the same rows), st.sel[j][..] = the token positions row j attends
/// to: when pos[j] + 1 <= 2051, all of 0..=pos[j]; else the top 512 complete groups (pos[j] + 1) / 4 by
/// sum_h relu(q_h . k_g) / sqrt(128) (ties to the lower group), expanded to 4 tokens each, then the open tail
/// 4 * G .. pos[j]. Ascending, -1 padded to 2051. t <= max_rows.
pub fn qsa_select(w: &QsaWeights, st: &mut QsaDevState, x: &DeviceBuffer<f32>, x_stride: usize,
                  pos: &DeviceBuffer<i32>, t: usize) -> Result<()>;

/// Attention over an index list (same arithmetic as attn_decode_rows' prep: q/k RMSNorm, partial RoPE, K/V written
/// at pos[j]; then softmax over the listed positions, split-K, times sigmoid(gate)). `sel` = [t][2051] -1 padded.
pub fn attn_sel_rows(qkv: &DeviceBuffer<f32>, k_off: usize, v_off: usize, in_stride: usize,
                     q_norm: &DeviceBuffer<f32>, k_norm: &DeviceBuffer<f32>, st: &mut AttnDevState,
                     sel: &DeviceBuffer<i32>, o: &mut DeviceBuffer<f32>, o_stride: usize,
                     pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<()>;
```

Decode / verify windows keep calling the existing dense kernels; those return early for rows with pos + 1 > 2048,
and the sparse path returns early for rows with pos + 1 <= 2048, so below 2048 tokens the output is bitwise unchanged.
Capacity: `--max-context N` (generate / serve) and `TpEngine::new_state_ctx(N)`; f16 KV opt-in later (`WM_KV=f16`).

## Done
- wm-ref indexer (`indexer_select`, `attn_core_sel`; `ref-forward` writes `selections.txt`, `--logits-from P`).
- HF reference script `bench/ref/hf_qsa_ref.py` (BF16 checkpoint, f32 activations, layer-at-a-time, CPU).

## NEXT
1. R0 check: HF vs wm-ref (BF16 GGUF) on `bench/ctx/r0-math-3000.tokens`: taps, logits past 2K, selection sets.
2. Engine: capacity, `QsaDevState`, kernels above, decode / windows / rollback, MTP drafter past 2K.
3. f16 KV switch; KL at 4K / 16K; t/s at 2K / 8K / 32K (ABBA).

## BLOCKED
- Nothing.

## QUESTIONS FOR THE LEAD
- None yet.
