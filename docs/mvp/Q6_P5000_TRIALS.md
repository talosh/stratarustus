# Q6 on two P5000s — what to check and try next

Start with the time to first token (TTFT) for a fresh, near-2K prompt. The chunked prefill path already exists. Establish what it saves on the current binary, then use a two-card trace to choose between the grouped experts and the row-by-row Gated DeltaNet (GDN) recurrence. For generation-heavy workloads, the first inexpensive trial is the MTP draft-depth control.

## Evidence at handoff

| Workload | What the next model can rely on |
|---|---|
| Greedy generation | Four interleaved runs per arm and prompt, 512 generated IDs. Plain → MTP emitted tokens/s were 76.8 → 115.1 on code, 74.9 → 119.0 on JSON and 75.9 → 108.2 on prose. Output hashes match within each prompt. These are historical engine decode timings with the INT8 activation path. [Code](../../bench/runs/m5-e084-87-code1-20261210/summary.json) · [JSON](../../bench/runs/m5-e084-87-json-20261210/summary.json) · [Prose](../../bench/runs/m5-e084-87-prose-20261210/summary.json) |
| Fresh prompt | A4-1 reported 202 → 386 prompt tokens/s at about 2K and equal 32-token continuations. The speedup is **unverified**. At 512 rows card 0 previously ran out of memory. A4-3 subsequently removed 32 MiB of allocations per card at that size. The new fit and TTFT need measurements. [A4 ledger](../../EXPERIMENTS.md) |
| Accuracy | On 202 matched positions, mean KL against the file-native scalar reference was 5.18e-3 for planar INT8 and 4.37e-13 for exact dense and GatedResidual activations. Equal greedy IDs between optimization arms establish a different property from reference logit agreement. Chunked prefill currently dispatches higher-precision modes to windows. [Correctness criteria](../../CORRECTNESS.md) · [Prefill dispatch](../../crates/wm-engine/src/tp/prefill.rs) |

## First run on an available pair

At the December 10 handoff, `a2-q6-live-20261210/raw/smoke.json` passed 18/18 API checks. Its `greedy_generate.json` matched all 72 API and direct output IDs on the 34-ID prompt. The paired prefill run `a4-q6-ctx2016-20261210` had started. Check its `summary.json` and eight sample records before scheduling a repeat.

1. Read the latest A2-LIVE and A4-4 entries and inspect their run directories. Reuse completed results with matching settings. The live API smoke and the engine timing experiment have separate outcomes. Check GPU ownership with both `nvidia-smi` and `llama-ctl status` before each GPU run. An off production profile can coexist with an active benchmark.
2. Work from the repo root with a Westmere release build, run `tools/check_isa.sh`, and confirm the binary contains sm_61. Use the model directory and shared GPU lock from the local staging configuration described in [HANDOVER.md](../../HANDOVER.md). If the integrated API still needs its smoke, use `bench/serve/api_smoke.sh` with `STRATA_WM_SERVE_DIR` set and check the final API/direct ID comparison.
3. For A4-4, compare window prefill with the bounded 256-row path on the **same binary**. This recipe uses the first 2,016 IDs of the tracked fixture and leaves room for 32 greedy IDs in the 2,048-token context. Set `MODEL_DIR` and `GPU_LOCK` from the local staging configuration in the shell first.

```bash
run_dir=$(mktemp -d bench/runs/a4-4-q6-2k-XXXXXX)
cut -d, -f1-2016 bench/m5/prompts/ttft-2048.ids > "$run_dir/prompt.ids"
flock -n "$GPU_LOCK" python3 bench/m5/ab.py "$MODEL_DIR" "$run_dir" \
  --tokens-file "$run_dir/prompt.ids" --max-new 32 --pairs 4 --sample-vram \
  --common-env "WM_Q8_PLANES=1,WM_GRAPH=1,WM_SPEC=mtp,WM_MTP=$MODEL_DIR/mtp-rt,WM_MTP_DEPTH=3,WM_MTP_MIN=0.5" \
  --arm window:WM_PREFILL=window --arm chunk256:WM_PREFILL_CHUNK=256
```

Check that the resolved settings report `window` and `chunk:256`, with MTP enabled in both. Record the paired TTFT differences, prompt tokens/s, all 32 IDs and sampled peak MiB per device. The 100 ms sampler can miss brief peaks. Check 512-row headroom using the actual 256-row allocation and remaining scratch growth before a separate 256 vs 512 trial.

Check logits with identical teacher-forced histories against `wm-ref`. Exercise the actual chunk entry point and compare the first logits after chunk boundaries and a partial final chunk. A token-at-a-time reference run alone cannot validate chunk execution. Record positions covered, mean/max KL, top-1 and top-five overlap, and the first mismatch. Apply the [2K L3 thresholds and L4/L5 checks](../../CORRECTNESS.md). Record any pre-existing precision failure separately from drift introduced by the candidate.

## Ranked experiments

Register one hypothesis at a time in [EXPERIMENTS.md](../../EXPERIMENTS.md). Capture one diagnostic trace separately from the timed pairs. For prefill, break out grouped gate/up and down, GDN convolution and update, GatedResidual, attention, exchange waits and MTP prompt fill on each card. Use elapsed critical-path time when ranking them because the cards overlap.

For the grouped expert control, use the existing real-weight L0 test on idle hardware. Set both variables so the test executes the expert section.

```bash
WM_GPU_TESTS=1 WM_GGUF="$MODEL_DIR/trunk40-UD-Q6_K_XL.gguf" \
  flock -n "$GPU_LOCK" cargo test --release -p wm-cuda --test prefill_kernels -- --nocapture
```

| Priority | Change to try | Evidence and keep criterion |
|---|---|---|
| 1. Issue only occupied expert tiles during prefill | Count active tiles from the existing per-expert offsets. Compare the current rectangular grid with a device-built list of occupied expert/tile pairs, holding tile dimensions, Q6 unpack and accumulation order fixed. Include list construction in the timing. | With 256 rows, top-8 routing gives 2,048 assignments across 256 experts. The wide kernel reserves eight 32-pair tiles **per expert** and returns immediately on empty tiles. Measure actual occupancy and empty blocks on real prompts. Keep only for bitwise expert output and lower paired TTFT including the final short chunk. A4-1 attributed 35% to experts on an earlier profile. [Kernel and launch grid](../../crates/wm-cuda/kernels/prefill.cu) |
| 2. Run GDN over consecutive prompt rows | Compare the current row loop with chunk convolution and a per-head update that consumes rows in order. Keep the recurrence, reductions and final convolution history identical. Move this trial ahead of the expert trial if the timeline puts GDN first. | Each of the 30 GDN layers calls two kernels per row on each card, or **15,360 launches per card** for one full 256-row chunk, by source count. Measure launches, GPU time, spills and TTFT. Require bitwise outputs and terminal state at lengths 1, 255, 256 and 257, followed by an MTP rejection and continuation. [Row loop](../../crates/wm-engine/src/tp/prefill.rs) · [CUDA step](../../crates/wm-cuda/kernels/gdn_step.cu) · [Layer count](../QWEN4_MATH.md) |
| 3. Retune MTP for the cheaper verifier | At the existing probability gate of 0.5, compare depth 3 vs 4 first. If the trace supports a gate change, test it separately at fixed depth. | E080 priced depth before E085–E086 reduced verifier cost. Record emitted IDs/window, draft, verify and rollback time, and emitted tokens/s for 512 generated IDs on code, JSON and prose. Check each against plain greedy at the same precision, including a rejected draft near capacity. [Verifier measurements and prompts](../NEXT_PLAN.md) |
| 4. Reduce the cost of higher-precision activations | For `WM_ACT=x3`, compare the current eight-row window kernel with staging the residual activation planes in smaller row tiles. Keep all three passes and their accumulation order. | E091 measured 56.3 ms for an eight-row x3 window and identified a shared-memory capacity limit. Time the same x3 workload in both arms. Require matching logits, rollback state and improved TTFT or emitted throughput on the target workload. E090 already rejected simple f32 staging. [E090–E091](../../EXPERIMENTS.md) · [Multi-pass dispatch](../../crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu) |

For **multi-turn chat**, prioritize a prompt-end checkpoint if traces show thinking-on requests rereading a long shared prefix. Capture the committed KV, GDN, convolution, PLE and MTP state at a reusable token boundary. A/B cold vs restored requests on the same conversation, verify identical first logits and continuation, and charge both save and restore time. For **sampled generation**, measure the full-logit device-to-host copy in the warm API path. If it is material, trial device top-k for ordinary requests with identical candidate ordering, probabilities and seeded picks, retaining the full-logit path for raw logprobs. [API measurements](../../BENCHMARKS.md) · [Observed prefix misses](API_STATUS.md) · [Sampling code](../../crates/strata-wm/src/serve.rs)

Publish the resolved config, per-pair differences, correctness result and keep/revert decision with each run ID. Keep raw samples under the ignored `raw/` directory. Use 8K and 32K timing only after the QSA context path has passed parity on this build. P2P transfers, eager-to-graph verifier conversion and concurrent drafter prompt work already lost on these two P5000s. Revisit them only with a trace identifying a changed bottleneck. [Hardware measurements](../../HARDWARE.md) · [E081 and E087](../../EXPERIMENTS.md)
