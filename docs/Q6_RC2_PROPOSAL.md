# Q6 RC2 proposal: faster generation, same output as RC1

**Status: adopted and deployed.** The owner approved the cutover on 2026-12-12; q6-rc2 (tag, engine source d7a9eb0) serves production with embeddings since 2026-12-13, at the owner's settings: context choices 96K (default, KV fully resident), 112K and 128K (KV auto). Deployment, production measurements and rollback: [Q6_DEPLOYMENT.md](Q6_DEPLOYMENT.md). The text below is the proposal as written before the cutover.

## Recommendation

Adopt rc2-gen **d7a9eb0** as Q6 RC2, after the owner's 2 h soak decision (below; the owner chose production testing instead). It produces the same tokens as RC1 and is faster where most serving time goes:
- MTP decode **+12% to +17%** over RC1 at 8K / 32K / 128K;
- greedy decode +1.3% to +1.7%;
- sampled MTP +11% to +15% and sampled plain +6% to +9% (G2, measured on the 9597090 candidate);
- prefill, KV promotion, resident experts and long-context capacity unchanged.

Every change is exact and can be switched off at run time (table below), so a problem found after cutover can be isolated without a rebuild.

## What changes from RC1

Engine changes only. The model files, front end, configuration template, KV policy, MTP policy (depth 3, chain cut 0.8) and activations (int8) are the same as RC1. Deployment and rollback are exactly those of [Q6_DEPLOYMENT.md](Q6_DEPLOYMENT.md), with the RC2 binary in place of RC1's.

| Change | Effect | Revert |
|---|---|---|
| G1 cache-only drafter catch-up | drafter −3 to −6% | `WM_MTP_KVONLY=0` |
| G2 device top-k for sampling | sampled MTP +11 to +15%, plain +6 to +9% | `WM_GPU_TOPK=0` |
| G3 T-row verify-window kernels | MTP +5.4% | `WM_WIN_ROWK=0` |
| G3b fused window exchange + inject | MTP +0.9% | `WM_WIN_XINJ=0` |
| G4 load-ahead sparse attention | greedy −1.0 to −1.5% ms/token, MTP +2.5% | `WM_ATTN_LAT=0` |
| G7 head-grouped sparse-attention PV | long-context MTP +3% | `WM_ATTN_HG=0` |
| G11 staged single-token uploads | greedy −0.2% ms/token | `WM_TOK_STAGE=0` |
| G12 same-card wait after two-card graph launches | MTP +1.3% | `WM_WIN_POSTWAIT=xdev` |
| G13 drafter output layer split across both cards | MTP +1.5%; card 1 holds 37 MiB more | `WM_MTP_HEAD_SPLIT=0` |
| G14 pinned readbacks of small results | about +0.3 to +0.6% | `WM_PIN_READ=0` |

Exactness:
- Greedy and MTP output ids are identical to RC1 in full at every context measured (8K–252K).
- MTP acceptance counts are identical to RC1.
- Seeded sampled output is identical with and without G2.
- G13 changes only the drafter's draft probabilities (by ≤ 4e-7); every draft's depth and acceptance is identical. Verification decides every emitted token, so output is exact whatever the drafts are.

Opt-in, not in the default: G8 (`WM_MV_SMEM=1`, +0.2%). Rejected and not in the code: G6, G9, G10. Details: [Q6_GENERATION_RESEARCH.md](Q6_GENERATION_RESEARCH.md), EXPERIMENTS.md.

## Performance

Final candidate d7a9eb0 against RC1's engine source (`bench/runs/q6r-final-7fd1479`), `bench/ctx/sweep.sh`, 400 new tokens; RC2 1 rep, RC1 2 reps. Run: `bench/runs/rc2-final-d7a9eb0`.

| Context | Prefill t/s RC1 → RC2 | Greedy t/s RC1 → RC2 | MTP t/s RC1 → RC2 | Free MiB in decode, card 0 / 1 | KV | Needle | ids == RC1 |
|---|---|---|---|---|---|---|---|
| 8K | 1172.8 → 1157.1 (-1.3%) | 69.7 → 70.8 (+1.6%) | 114.7 → 134.5 (+17.3%) | 1416/1408 (RC1 1408/1438) | resident | ok | 2/2 full; accepted 282→282 |
| 32K | 1186.0 → 1186.6 (+0.1%) | 69.2 → 70.1 (+1.3%) | 83.1 → 93.1 (+12.0%) | 1140/1134 (RC1 1132/1164) | resident | ok | 2/2 full; accepted 184→184 |
| 128K | 1079.0 → 1076.2 (-0.3%) | 66.2 → 67.3 (+1.7%) | 71.3 → 82.2 (+15.2%) | 114/106 (RC1 104/134) | promoted | ok | 2/2 full; accepted 183→183 |

- Prefill: 32K and 128K equal RC1. At 8K the MTP arm's prefill was the sweep's first (cold) run; the greedy arm's 8K prefill is 1,198 vs 1,199 t/s. Re-checked with four alternating 8K MTP runs (G13 and G14 off / on / off / on): prefill 1,170 / 1,172 / 1,173 / 1,171 t/s, all equal to RC1's 1,173; the sweep's 1,157 and a later 1,166 were run-to-run noise. Runs: `bench/runs/rc2-final-d7a9eb0-pf8k-*`, `-8kwarm`.
- Card 1 has 28 MiB less free memory at the 128K + MTP edge (106 vs 134 MiB: G13's 37 MiB, partly offset by 10 MiB the 9597090 candidate had freed; card 0 has 114 vs 104). KV still promotes.
- The full 512–252K sweep on the 9597090 candidate (BENCHMARKS, "Q6 RC2 candidate") showed the same pattern at all 13 contexts: MTP +6 to +11% (before G7, G11–G14), prefill unchanged from 2K to 252K, all needles answered.

## Qualification of d7a9eb0

Exclusive GPU, frozen binary `target/rc2-d7a9eb0/strata-wm`. Shortened to about 1 h at the owner's request.

| Gate | Result |
|---|---|
| CUDA kernel tests, default and f32 KV | 16 suites each, pass |
| Workspace tests | 28 suites, pass |
| ISA check | 0 VEX/EVEX |
| Context sweep 8K / 32K / 128K, MTP + greedy | all needles; ids identical to RC1 in full; acceptance identical |
| API smoke | 18/18, greedy API == `generate` |
| Agent tests, greedy and sampled | 6/6 and 6/6, 0 bad tool calls (conversations up to 71K tokens) |
| Robustness, resident and paged + promotion | all scenarios pass |
| Checkpoint restore vs cold, and with a forced demotion | identical; TTFT 0.42 s restored vs 28.0 s cold |
| 128K at the release ceiling (capacity 262,144), MTP | needle ok, ids identical to RC1, KV promoted; 81.8 t/s vs RC1 72.0 (+13.6%); free during decode 70 / 64 MiB (RC1 60 / 92) |

Earlier RC2 builds also passed (Q6_GENERATION_RESEARCH.md, release-gate runs):
- 9597090: full 512–252K sweep, 2 reps, all needles; 256K-ceiling runs at 64K / 96K / 128K, 0 misses.
- c5e8b59: API smoke 18/18, agent tests 6/6 + 6/6, robustness, checkpoint.
- G12 build: prefill-window logits byte-identical, robustness, checkpoint.
- G13 build: robustness (resident, paged + promotion), checkpoint (and with forced demotion).

## Trade-off: card 1 memory at the 128K edge

At the release ceiling (262,144) with 128K of context and MTP, card 1 has **64 MiB free** during decode, against 92 MiB in RC1. The difference is G13's 37 MiB copy of draft-head rows. It is inside the 40–70 MiB range Q6_DEPLOYMENT.md already lists as a known limit, and running short is not a failure: a long generation past the headroom demotes KV to paged (exact, about 5% slower decode). It does mean demotion comes about 28 MiB of KV sooner at that edge. If that matters in production, `WM_MTP_HEAD_SPLIT=0` returns the 37 MiB at a cost of about 1.5% MTP speed.

## Not run on the final candidate

- **2 h soak.** No RC2 build has had one; RC1 passed it. This is the main gap. Recommendation: run `tools/serve.sh run python3 bench/serve/soak.py --hours 2` on d7a9eb0 before cutover (exclusive GPU, about 2 h 10 min).
- The full 512–252K sweep (3 contexts here; 13 on 9597090).
- 256K-ceiling runs at 64K and 96K (128K was run).

## Rollback

As in Q6_DEPLOYMENT.md: stop the RC2 service and start RC1 (or the previous production profile). No state to migrate. For a suspected RC2-specific fault, the switches above isolate each change without changing the binary.
