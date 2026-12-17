# P015: merge of `seamless` into `p40` changes no output of the one-card engine (2026-12-17)

`origin/p40` 1fdfce8 (A) against the merge of `origin/seamless` fae7fbb into it (B). Quadro RTX 6000 host (Westmere),
GPU 0, production running beside the runs. Both binaries: CUDA 12.9, `WM_CUDA_ARCH=sm_61,sm_75`, cargo 1.99.
No speed claim (wrong card, shared with production).

Common: Q6 trunk + Q6 PLE shard, `WM_TC=0` (Pascal kernel path), `--expert-vram 1.5 --expert-ram 12`;
fast-engine cases also `WM_Q8_PLANES=1`. Prompts from `bench/m5/prompts/`.

| Case | Command | md5, A and B | Result |
|---|---|---|---|
| chunked prompt of 1,643 tokens, then 256 decode rows of logits | `ref-forward <out> --tp --gpu 0 --no-taps --score-tail 256 --tokens-file ctx-1900.ids` | `11b4da53f085d96ad7cf340d7f4ab091` (logits.bin, 254,285,824 B) | identical |
| greedy ids after a 701-token prompt | `generate --tp --gpus 0 --tokens-file l4-json.ids --max-new 64` | `87eaaea7c17a24f3bc75045a1582c363` (stdout) | identical |
| old token-by-token engine, first 48 ids of l4-prose | `ref-forward <out> --gpu 0 --no-taps` | `0fbdb240c35b615805312bb60c562199` (logits.bin, 47,678,592 B) | identical |
| B only: the first case with `WM_PS=1` | as the first case | `11b4da53f085d96ad7cf340d7f4ab091` | identical to A |

Also on B: `cargo test --release --workspace` passes; `tools/check_isa.sh` 0 VEX/EVEX; with `WM_GPU_TESTS=1`, the Q6 file and
`WM_TC=0`: `moe_slots` 1/1, `moe_q6k` 4/4, `moe_qk` 3/3, `prefill_kernels` 4/4.

Not run: anything on a P40; the two-card engine (it needs both cards, which production holds).
