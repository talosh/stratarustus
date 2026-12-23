# t6k-fill: prompt launches that leave the card idle (T030, T091–T100), 2026-12-23

2x Quadro RTX 6000 (sm_75, 72 SMs, 260 W limit), Q6_K_XL trunk, H2 split over both cards, context 147456, greedy, one token asked.
Baseline and change run in **one process**: `bench/serve/prompt_ab.py` flips the kernel switches between requests, arms interleaved and balanced over
the prompts, first token and its five logprobs compared across arms (no difference in any run). Effects come from a fit over all prompts of a run
with a quadratic drift; ± is one standard error. The JSON files hold every sample, the engine's command line, environment and SHA-256.

| Prompt tokens | all off, t/s | all on, t/s | gain | file |
|---|---|---|---|---|
| 256 | 1570 | 1901 | +22.7% ± 1.2 | total/mix-32k-256.json |
| 512 | 2346 | 2709 | +16.2% ± 0.7 | total/mix-32k-512.json |
| 1024 | 3168 | 3430 | +8.6% ± 0.5 | total/mix-32k-1024.json |
| 1536 | 3235 | 3599 | +11.4% ± 2.2 | total2/mix-32k-1536.json |
| 2048 | 3408 | 3457 | +2.6% ± 0.9 | total/mix-32k-2048.json, total2/mix-32k-2048.json |
| 4096 | 3736 | 3877 | +3.6% ± 1.6 | total/mix-32k-4096.json |
| 8192 | 3843 | 3998 | +4.0% ± 0.8 | total/mix-32k-8192.json |

One switch at a time (`engine4/`, `engine3/` for the first 32K run):

| Prompt tokens | `WM_GEMM_FILL` | `WM_QSA_FILL` | `WM_GDN_KEEP` | `WM_TC_LATE` | `WM_TC_FINE` |
|---|---|---|---|---|---|
| 256 | +8.4 ± 0.3 | +3.8 ± 0.3 | +1.3 ± 0.3 | +1.2 ± 0.3 | +7.2 ± 0.3 |
| 512 | +5.0 ± 0.1 | +2.2 ± 0.1 | +0.2 ± 0.1 | +1.6 ± 0.1 | +4.3 ± 0.1 |
| 1024 | +2.7 ± 0.1 | +1.1 ± 0.1 | +0.5 ± 0.1 | +1.3 ± 0.1 | +1.8 ± 0.1 |
| 2048 | +0.4 ± 0.3 | -0.0 ± 0.3 | +0.1 ± 0.3 | -0.2 ± 0.3 | +0.4 ± 0.3 |
| 32769 | +1.2 ± 0.1 | +0.9 ± 0.1 | +0.7 ± 0.1 | +1.1 ± 0.1 | - |
| 32769, first run | +1.4 ± 0.1 | - | +0.7 ± 0.1 | +1.2 ± 0.1 | - |

`engine/`: T030a's SwiGLU against T092 (no effect: its shape does not occur). `vs-prod/`: `engine_ab.py`, production binary (seamless-rtx-em7 f83a3dd)
against this build, p n n p. Kernel screens are in `raw/` (not in Git): build lines in `bench/kern/{rd,fill,pf}_bench.cu`.

    SW="--switch tc_late --switch gemm_fill --switch gdn_keep --switch qsa_fill --switch tc_fine"
    python3 bench/serve/prompt_ab.py --exe target/release/strata-wm $SW --arms 00000,11111 --fixture mix-32k \
        --sizes 256:12,512:12,1024:8,2048:10,4096:5,8192:3 --out bench/runs/t6k-fill/total
