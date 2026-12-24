# t6k-moe (2026-12-24): the experts of a window, and shorter drafter passes (T121-T127)

2x Quadro RTX 6000 (sm_75, NVLink), CUDA 12.9, governor `schedutil`, 260 W limit. UD-Q6_K_XL trunk + MTP head, production settings (`WM_SPEC_LENIENT=0`,
`--max-context 147456`, no embeddings), everything of `../t6k-draft` on. Sampled replies: temperature 1, top-k 20, top-p 0.95, fixed seeds, 6 workloads x 2 seeds x 2 rounds
(n = 24), 256 tokens each, at 35K behind text from `src-128k.tokens`. Arms are separate engine processes in the order a b (c) (c) b a (`bench/serve/decode_switch_ab.py`).

| File | What |
|---|---|
| `lowbit.txt` | T121: the drafter with 4- or 3-bit weights beside the real one, 233 windows: share of drafts kept, tokens per window |
| `expert-bench.txt`, `expert-limit.txt` | T122: expert kernels before and after by rows of a window (`bench/kern/expert_bench.sh`), with real, equal and distinct experts; the same kernels with their loads only, and with the weights in L1 |
| `reg-ab-{0k,35k}.txt` | T122 on replies |
| `ring-bench.txt` | T123: a window's projections with a row per warp on its way (`WM_Q8_RING=1`, removed) against without |
| `chain-first-try.txt`, `router-only.txt`, `few-sms.txt`, `chain-bench.txt` | T124: a layer's expert block in a graph of 12 layers (`bench/kern/chain_bench.sh`): the shared expert inside the last kernel; only router and routing merged; the shared expert held to 8 or 6 SMs; as built |
| `chain-ab-{0k,35k}.txt` | T124 on replies |
| `drafter-ab-{0k,35k}.txt` | T125 and T126 on replies, both off / T125 / both |
| `nolink-window.txt`, `nolink-ab-{0k,35k}.txt`, `store-bench.txt` | T127: without NVLink, as on the machine with two Quadro RTX 5000: window times before and after the fix, by switch; replies; stores over the link by size |
| `prod-ab-{0k,35k,110k}.txt`, `engine-ab.txt` | the production engine (398c176) against the engine to install: replies; prompts and identity |
| `gate.txt` | the gate of the engine to install |
