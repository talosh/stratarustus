# t6k-s2-20261213: RC2 vs `rtx6000-s2`, 8K-128K

2x Quadro RTX 6000, Q6 (UD-Q6_K_XL), `WM_Q8_PLANES=1 WM_GRAPH=1`, 400 new tokens, context = prompt + 512, `bench/ctx/sweep.sh`,
fixtures `src-{8k,32k,96k,128k}` (source code with a needle). Prompt column: the MTP runs.

| Context | Prompt t/s | Greedy t/s | MTP t/s | Peak VRAM per card |
|---|---|---|---|---|
| 8K | 2211 → **3465** (+56.7%) | 126.5 → **136.2** (+7.7%) | 235.6 → **250.8** (+6.4%) | 14.9 → 14.9 GiB |
| 32K | 2285 → **3722** (+62.9%) | 124.8 → **134.3** (+7.7%) | 161.7 → **172.5** (+6.7%) | 15.1 → 15.1 GiB |
| 96K | 2023 → **3593** (+77.6%) | 119.8 → **129.8** (+8.3%) | 166.6 → **176.6** (+6.0%) | 15.5 → 15.8 GiB |
| 128K | 1939 → **3500** (+80.5%) | 118.5 → **127.5** (+7.6%) | 143.9 → **152.1** (+5.7%) | 15.8 → 16.1 GiB |

- Order: base-1, (a build since replaced, twice), base-2, fixed-1, base-3 (8K / 32K), fixed-2, final-1 (96K / 128K, 2 reps), base-4
  (96K MTP). The replaced build had the T022 race; its rows are not used or listed.
- `set` in rows.tsv: `base` = RC2 206f1ff; `new` = this branch; `superseded` = 96K / 128K before T023 (KV paged).
  8K / 32K come from the build before T023, which only changes contexts past 64K.
- Output ids identical across all runs of a fixture and mode; needle found in every run.
- Binary of the final build: sha256 d4a8bb29...

## T024 and T025
- `t024/`: checks of the P5000 gating (`window.txt`: determinism, launches, kernel tests, server turns, 32K speed; `rc3` = this branch
  merged with the picture and feed work; `pascal_code.txt`: sm_61 machine code). At 32K with `WM_CC=61`: 2293 / 2286 t/s prompt and
  160.7 / 159.9 t/s decode, against RC2's 2305 / 2293 and 160.7 / 158.9.
- `t025/`: draft policy sweep, per run (`rows.tsv`) and medians (`summary.json`).

## T026 and T027
`t026/`: `ls_bench.txt` (T026), `wr_bench.txt` (T027, all tiles), `wr_small_t.txt` (T027, 16-1024 tokens; `bench/kern/wr_bench.cu` is in
this state), `ab-32k.txt` (full engine, `WM_TC_WIDE` 0 / 1).
