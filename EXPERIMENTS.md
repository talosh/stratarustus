# EXPERIMENTS — ledger

One entry per hypothesis, failures included. Format: ID · date · hypothesis · test · result · decision.
E0xx are pre-project findings, made with upstream builds in `/home/agent/strata-sweep` (see BENCHMARKS.md B0).

| ID | Date | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|---|
| E001 | 2026-12-09 | Prebuilt upstream 0.1.77 engine runs on the X5680 | start a server | exits: "does not support AVX2 with FMA and F16C" | build from source with `STRATA_ISA_FLOOR=none` |
| E002 | 2026-12-09 | The `.strata` host builds without AVX2 | build engine/src/q4lite | sk_codecs.cpp is forced to `-mavx2 -mfma -mf16c` | patch 0001 (`Q4LITE_ISA_FLOOR_NONE`) |
| E003 | 2026-12-09 | Layer split over 2 cards beats 1 card | Q4 2x vs 1x | 78.0 vs 48.2 out t/s (MTP on in both) | keep 2x |
| E004 | 2026-12-09 | MTP drafter (`--spec 3`) helps | Q4 2x vs Q4 2x without MTP | 78.0 vs 47.7 (+64%) | keep |
| E005 | 2026-12-09 | English draft vocab helps MTP | Q4 2x with vs without `draft_vocab.bin` | 78.0 vs 66.1 (+18%) | keep |
| E006 | 2026-12-09 | `--pipeline-windows 2` helps | with vs without, Q4 and Q5 | +12% (Q4), +10% (Q5) | keep |
| E007 | 2026-12-09 | `STRATA_MTP_STAGE0` (drafter on GPU 0) helps | Q5 2x | 68.8 vs 69.8 | rejected (noise) |
| E008 | 2026-12-09 | Ultra + PLE-Q8 is usable on the `.strata` host | 1x on GPU 1 | ~1.9 out, ~6 prompt t/s; 59% of experts on CPU through plain C++ | rejected as configured; the host is single-GPU → H6 |
| E009 | 2026-12-09 | Repo build (`tools/upstream.sh build`) matches production 0.1.77 | smoke suite, Q6 2x, greedy; `--deterministic` arms repo, prod, repo (`bench/runs/m0-smoke-20261209`) | default settings: 2 of 4 replies identical, 2 diverge (expected without AVX-512). Deterministic: **4/4 byte-identical** repo = prod = repo again. Decode 61–76 t/s default, 44–57 t/s deterministic | M0.1 done; the repo build is the reference |

## Open hypotheses (from ROADMAP.md)

H1 one card idle during decode · H2 expert parallelism · H3 graphs and fewer syncs · H4 small-M verify kernels · H5 grouped prefill · H6 Ultra on 2 cards · H7 CPU spill path · H8 PLE in RAM.
