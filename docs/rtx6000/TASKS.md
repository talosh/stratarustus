# Tasks for the RTX 6000 session (branch `rtx6000`)

Read docs/RTX6000_PLAN.md first (split, protocol, rules), then AGENTS.md, CORRECTNESS.md, HANDOVER.md, STATUS.md.

## Current block: T0 bring-up and parity (Q6)

1. Clone to `/nvme/stratarustus`, `git checkout rtx6000`, `git merge origin/main`. Build with `WM_CUDA_ARCH=sm_75`
   (CUDA 12.9). Run `tools/check_isa.sh` on the binary. Create `docs/rtx6000/EXPERIMENTS.md` and `docs/rtx6000/STATUS.md`.
2. Models: `/nvme/stratarustus-data/models/qwen4-35b-a3b/`. Q6 = `trunk40-UD-Q6_K_XL.gguf` + `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf`; MTP default-on needs `mtp-rt/` next to the trunk (it is there).
3. Correctness on sm_75, in this order: `window-test` (60/60 + rollback), ids of plain vs MTP on the 3 L4 prompts
   (`bench/m5/prompts/l4-{code1,json,prose}.ids`, L5), `ref-forward --tp` on `/nvme/stratarustus-data/oracle/l2-code1/seq.txt`
   then `bench/oracle/kl.py` against `.../oracle/l2-code1-wmref`, default and `WM_ACT=f32` (P5000 values: 5.2e-3 and 4.4e-13).
4. Speed: `bench/m5/ab.py` plain (`WM_SPEC=off`) vs default MTP, 4 pairs, 3 prompts, `WM_Q8_PLANES=1 WM_GRAPH=1`; also `WM_ACT=f32`.
   Then one nsys profile of default decode; list the top kernels and where Turing differs from the P5000 profile
   (P5000: dense q8 planes 25%, experts 24%, GatedResidual 16%, drafter 12%, exchange 5%).
5. Write the results to `docs/rtx6000/STATUS.md` (with NEXT / BLOCKED / QUESTIONS FOR THE LEAD), commit, push `rtx6000`.
   Then start T1 (Q8 fully resident) per the plan, registering each step as T-experiments.
