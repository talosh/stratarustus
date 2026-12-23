# Plan: next Turing improvements (2026-12-13, not started)

Q6 on 2x RTX 6000. Gains are estimates unless marked measured. Rules stay: bitwise by default, one hypothesis per experiment, pass
mark written before the run, Pascal default and Turing changes gated (T024), general gains to both cards once a P5000 run confirms them.

## Where the time goes now
- **Every request, before the first token: about 0.36 s** (production c9cee5a, 39-token prompt, 12 requests: wall minus decode is the
  same at 8, 64 and 256 new tokens). Then about 0.05 s to rebuild the decode graphs: 8 tokens decode at 105 t/s, 256 at 302.
- **Prompt, 32K** (before T027): cards busy 95–97%. Dense GEMMs 19.7%, experts 14.3 + 5.7%, GDN recurrence 9.4%, GatedResidual 9.2%,
  attention scores 7%, sgemm2 5.8%, weighted V 5%, prep 3.7%.
- **MTP decode, 32K** (profile g32k; tracing inflates gaps): cards busy 66–70%. Of the rest, about 11% of a 200-token run is the one-off
  graph building; gaps above 50 us at graph launches and token hand-over take 9–15% of the steady part; gaps below 5 us 7–8%.

## Steps, in order
| # | Step | Why | Expected | Pass mark | Production off |
|---|---|---|---|---|---|
| 0 | Merge `main` (4eb5d29) into this branch | `main` has T014 / T015b on for every card and the P5000 results: T016–T020 gain there too (+3.6 to +5.5% prompt with T022 / T023). Un-gate those; keep T008, T009, T012, T013 and the tensor cores Turing-only. The machine-code baseline becomes `main` db3b305 | none here | hashes equal; `pascal_code.py` and `launch_compare.py` against db3b305 | 10 min |
| 1 | T028: the fixed 0.36 s per request | Suspects, to be timed first: scratch allocated and released per prompt, pinned buffers (about 100 ms), two prompt passes around the checkpoint. Keep them between requests where VRAM allows; send short prompts through decode windows as the live feed does | 0.36 → 0.15 s | at least −0.1 s at 40 and 400 tokens, 32K speed and peak VRAM unchanged | 20 min |
| 2 | T029: keep decode graphs between requests | Every fresh prompt drops them (`st.graph = None`), though the buffers often do not move. Rebuild only when a captured address changes | −0.05 s per request | replies equal over `serve_turns.py` with promotion, rollback and resume; short replies at least 20% faster to decode | 15 min |
| 3 | **Done 2026-12-23, rejected; T092–T100 came out of it (+4% prompt).** T030: wider read reuse (T027) in the expert and SwiGLU tensor-core kernels | Same limit: bytes read from shared memory. T027 gave ×1.2 on its kernels, +1.6% of the prompt | +1–2% prompt | kernel ×1.05 and no loss at 64–1024 rows; then +0.5% at 32K | 15 min |
| 4 | T031: steady gaps in MTP decode | About 0.45 ms idle at each verify-graph launch, 0.2–0.3 ms at each drafter hand-over, under tracing. Measure without tracing first; then feed the drafted token back on the card and launch the verify graph earlier | +3–6% MTP | +1.5% on the 8 chat workloads, none loses 2% | 25 min |
| 5 | T032: fuse the GatedResidual norm / combine pairs in decode | gr_a, gr_b, gr_norm, gr_mid: about 17% of decode kernel time in some 36000 short launches per card and 200 tokens | +2–4% decode | +1% greedy and MTP | 15 min |
| 6 | T033: draft depth by running acceptance | Fixed policies are flat (T025), but 5 / 0.65 gains 5–6% on tools and math and loses 4% on JSON | +2–3% at most | T025's rule | 15 min |

Steps 1 and 2 are not Turing-specific: they should help the P5000 as well, and go to both once measured there.
Total GPU time about 2 h, in separate stops; code is written with production up. Earlier estimates ran over, so each step stops at its
own limit. Deploy after steps 2, 4 and 6, not after each.

## Not planned
- PCIe peer copies (pathological on the P5000 machine; no NVLink here), lossy options, larger prompt chunks (T010: no gain).
- More MMA tuning of the dense GEMM: the rest of its time is float accumulation, which bitwise output needs.
- The Q8 trunk: other expert kernels, never measured here; a campaign of its own.
