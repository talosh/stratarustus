# t6k-survey (2026-12-24): where the time goes, and what the first fixes give

2x Quadro RTX 6000 (sm_75, NVLink), CUDA 12.9, governor `schedutil`, 260 W limit. Model: UD-Q6_K_XL trunk + MTP head. Production engine settings (`WM_SPEC_LENIENT=0`,
`--max-context 147456`, no embeddings). Sampled replies: temperature 1, top-k 20, top-p 0.95, fixed seeds. The context is text from `src-128k.tokens`, cut to length; the
questions are the `wl/*.tokens` workloads. Arms are separate engine processes in the order a b (c) (c) b a; the gain is the mean of the paired per-reply ratios.

| File | What |
|---|---|
| `budget-0k-35k.json`, `budget-60k-110k.json` | speed, window, drafter and acceptance figures by context, production kernels |
| `kernels-before.txt` | every kernel of 3-row windows at 0, 35K and 110K (`bench/m5/decode_rank.py`) |
| `rowcost-*.json`, `rowcost.py` | cost of a window by its number of rows |
| `draft_dump.py`, `sim.py`, `draft_policy.py` | T102: record draft chains (`WM_SPEC_DUMP`), compare drafting rules offline, calibrated stop rule |
| `qsa_bench.txt`, `pv_bench.txt` | T104 and T106 against the production kernels, every output compared |
| `pre-rows-0k.txt` | T031, empty context |
| `switch-ab-35k-a.txt`, `-b.txt` | first versions of T104, T105, T106 at 35K, one round each |
| `switch-ab-35k-c.txt`, `switch-ab-110k.txt` | T104 + T106 + T031 at 35K and 110K, two rounds |
| `drafter-graph-35k.txt`, `drafter-peer-35k.txt` | T107 and T108 on top of them at 35K, two rounds |
| `switch-ab-0k.txt`, `switch-ab-35k-all.txt` | all four (T104, T106, T031, T108) against the production kernels, empty context and 35K, two rounds: the figures to quote |
| `drafter_pass.py`, `drafter-pass-35k.txt` | one drafter pass on card 0, step by step, from a trace (`bench/m5/decode_trace.py`), production settings and with T106 + T107 + T108 |
| `determinism.txt` | hashes of every draft probability and of the ids, switches off and on (8K, 96 tokens) |
| `pascal-code.txt` | the P5000's machine code of the changed files is the same; the new kernels are only launched with the switches |

The production log behind "Where users wait" in `docs/rtx6000/SPEED_SURVEY.md` stays on the machine; only totals were taken from it.
