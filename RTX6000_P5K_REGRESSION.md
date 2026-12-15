# p5k-speed on the RTX 6000 (sm_75): int8 prompt numerics broken (found 2026-12-15 on the RTX 6000 host)

Merging `p5k-speed` 0b8ceba into `rc3-prod` 3ab02b2 (branch `ikuri-engine` here, local only) builds, passes the CPU
tests and the ISA check, but the default int8 configuration (WM_Q8_PLANES=1 WM_GRAPH=1, huihui Q6 trunk) is wrong on
the Turing cards. `ref-forward --score-tail 256`, src-8k's first 2048 tokens, KL against production's exact config
(WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32):

| binary | KL mean | top-1 |
|---|---|---|
| production rc3-prod 3ab02b2, int8 | 0.0199 | 94.9 % |
| merge, int8 | 1.31 | 48.4 % |
| plain origin/p5k-speed 0b8ceba, int8 | 1.31 | 48.4 % (same numbers as the merge) |
| merge, exact | byte-identical to production exact | |
| merge, int8 with WM_TC=0 | 0.0199 | 94.9 % |
| merge, int8 with WM_PREFILL=window | 0.0186 | 94.5 % |

- Bisect over origin/p5k-speed (good 4eb5d29): first bad commit **01daf05** (Merge x2-prod; PP-0..PP-8); 4546013 good.
- Still broken with WM_MOE_FUSED2=0, WM_TC_WIDE=0, WM_GR_T1=0, WM_X2F_SW=0, WM_PREFILL_GR=rows, WM_GR_FUSE=0.
  So: the chunked prompt with the INT8 tensor-core GEMMs (T006, plain / SwiGLU, `wm_mmq_q8p` / swiglu dispatch in
  prefill.cu); upstream qualified 01daf05 on the P5000, which has no tensor cores.
- Production was not changed. `crates/wm-cuda/tests/prefill_kernels.rs` (mmq vs matvec, rel err 1.0) fails on
  rc3-prod as well, so that test is stale for the tensor-core path, not evidence for this bug.
- Fixture rows: runs/src-2k-*, runs/bis-*, runs/sw-* (logits, outside Git).
