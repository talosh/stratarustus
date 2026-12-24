# t6k-draft (2026-12-24): DFlash2 against the MTP head, a better stop rule, and fewer small steps in a window

2x Quadro RTX 6000 (sm_75, NVLink), CUDA 12.9, governor `schedutil`, 260 W limit. UD-Q6_K_XL trunk + MTP head, production settings (`WM_SPEC_LENIENT=0`,
`--max-context 147456`, no embeddings), the kernels of T031 / T104 / T106 / T108 on. Sampled replies: temperature 1, top-k 20, top-p 0.95, fixed seeds; the prompts are the
`wl/*.tokens` workloads, at 35K behind text from `src-128k.tokens`. Arms alternate; from `merge-ab` on they are separate engine processes in the order a b (c) (c) b a, 256 tokens per reply.

| File | What |
|---|---|
| `dflash-policy-t0.txt`, `-n0.txt`, `-c0.txt` | T109: both drafters on the same recorded windows (thinking, not thinking, old prompt format), 24 replies each, cross-validated stop rules, by cost of a DFlash2 pass (`bench/dflash/policy.py`) |
| `rowcost-{0k,35k}-pre{0,1}.json` | cost of a window by its rows, `WM_PRE_ROWS` off and on: [ms per step, window, drafter, one drafter pass] (`../t6k-survey/rowcost.py`) |
| `rule-fit.txt`, `rule-fit-7.txt` | T110: the stop rule fitted to four and to seven features of a draft's distribution, 6 folds by reply; the first is the one built in |
| `rule-check.txt` | every decision of the engine recomputed from the recorded distributions (`bench/dflash/rule_check.py`) |
| `rule-ab-{0k,35k}.{txt,json}` | new rule against the old one in one process, alternating (`bench/dflash/rule_ab.py`), 144 and 96 replies per rule; per reply: tokens, ms, end, drafts kept, drafts |
| `fuse-bench.txt`, `half-bench.txt` | T111 + T112 and T113: merged kernels against the launches before (`bench/kern/{fuse,half}_bench.sh`), one card |
| `exchange-bench.txt`, `split-bench.txt` | T114, T115, T118 and T119, T120: ways to exchange, 80 exchanges as one two-card graph (`bench/kern/spin_bench.sh`); half a GatedResidual (`grsplit_bench.cu`) |
| `merge-ab-0k.txt`, `xspin-ab-0k.txt` | T111-T113 and T115 / T118 on replies, two rounds, same tokens |
| `merge-split-ab-{0k,35k}.txt` | before T111 (`t110b`), T111-T118, and with T119 on top |
| `prod-ab-{0k,35k,110k}.txt`, `engine-ab.txt` | the production engine (398c176) against the new one: replies; prompts and identity |
| `lost-message.txt` | an engine that loses one message between the cards in its 200th window: foreground, then background job |
| `pascal-code.txt` | the P5000's machine code of every changed kernel file, before and after |

The recorded distributions and the reference drafter's inputs (GB) stay on the machine; `bench/dflash/collect.py` makes them again.
