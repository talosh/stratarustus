# Q6-RC2: generation acceleration and quality research (started 2026-12-12)

Research branch `rc2-gen`, starting from `q6-rc1` (0da87d9).
- q6-rc1 stays the protected production reference. Its binary is kept unchanged as `target/rc1-0da87d9/strata-wm`, and every A/B runs against it.
- Scope: generation at 96K–128K (ceiling 262,144). That covers greedy, speculative verification, the MTP drafter and sampled inference.
- Prefill, resident experts, long-context capacity and the release gates must not regress.
- Experiment rows are `RC2-G*` in `EXPERIMENTS.md`.
- Switches stay opt-in until qualified. RC1 behaviour is the default.

## Status

| Item | Spec section | State | Result |
|---|---|---|---|
| RC2-G0 instruments (`WM_SPEC_TRACE`, `WM_SERVE_PROF`) | 1 | done | diagnostics |
| RC2-G1 cache-only drafter catch-up (`WM_MTP_KVONLY=1`) | 2 | done, opt-in | bitwise on 10/10 workloads; catch-up passes −8 to −17%, drafter −3 to −6%, decode wall −0.4 to −1.1% |
| RC2-G2 device top-k for sampling (`WM_GPU_TOPK=1`) | 6 | done for plain sampling, opt-in | exact (ids identical in 96 seeded requests); sampled MTP +11.0%, sampled plain +6.3% |
| Routed-expert decode precision audit | 5 | done | docs corrected: decode / verify experts are f32 activations, not int8 |

## Findings

### Drafter (section 2)

- After a drafter pass only the last row's residual is read: by the head, or by the next chained pass. Earlier rows need only their K/V. `WM_MTP_KVONLY=1` stops rows 0..t−2 after the K/V write, and stops head-less passes there entirely.
- Drafts and probabilities stay bitwise identical: ids and every logged draft probability matched on 10 workloads, up to 64K.
- The gain is small. The drafter is about 10% of decode wall time, and a chained 1-row pass (0.90 ms short, 1.01 ms at 8K–64K) is the floor every window pays.
- An all-rejected window's 1-row catch-up costs 0.3 ms more than the same chained pass. Hypothesis, to be checked in the profile: the extra is the trunk's GDN rollback copy (`commit_bank_copy`, queued only after a rejection) running ahead of it, not drafter work.

### Sampling (section 6)

- The host path cost about 0.25 ms per row: the pageable, synchronous full-row download on two cards plus a 248K host scan. A verify window pays that for every row.
- The device top-k removes both. What remains on the host is the FP64 softmax over ≤ 64 candidates, the cuts and the RNG draw, all unchanged, so seeded ids are identical.
- Requests with penalties, logit bias or logprobs still take the host path.

### Precision audit (section 5)

- `q6k_block_dot16` (decode and verify routed experts) multiplies f32 activations by the Q6_K codes and accumulates in f32. `WM_ACT` does not affect it.
- Q6_FINAL_OPTIMISATION.md, Q6_PRODUCTION_QUALIFICATION.md, CORRECTNESS.md and ARCHITECTURE.md said these experts used int8 activations. All four are corrected.
- The int8 error in decode therefore comes from the dense projections and the GatedResidual inputs, not from the experts.
