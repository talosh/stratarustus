# EXPERIMENTS — branch `rtx6000` (2x Quadro RTX 6000, sm_75)

Same rules as the main ledger (EXPERIMENTS.md, AGENTS.md rule 8): register before running, one change per entry, a
revert switch, ABBA A/B with run packages under `bench/runs/t6k-*`, losses recorded. IDs `T001...`.

| ID | Date | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|---|
| T001 | 2026-12-10 | Bring-up: the main-branch engine (E089 head) built for sm_75 runs unchanged on Turing; window path, L5 and KL vs wm-ref match the P5000 results. Tooling: `build.rs` accepts a comma list (`WM_CUDA_ARCH=sm_61,sm_75` fat binary) and rebuilds on `WM_CUDA_ARCH` change; `ab.py` records the GPU names and the binary's cubin archs instead of hardcoded P5000 / sm_61. | `tools/check_isa.sh`; cuobjdump arch list; `window-test`; ids plain vs MTP on the 3 L4 prompts; `ref-forward --tp` on l2-code1 + `kl.py` vs wm-ref, default and `WM_ACT=f32`. | Build: sm_75 only and sm_61+sm_75 fat both build; 0 AVX-class instructions. Rest: running. | |
