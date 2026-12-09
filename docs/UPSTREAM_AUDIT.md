# Upstream audit (M0.3), in progress

Pin: v0.2.29 `3f72fa2`. Paths are relative to `upstream/strata/`.
Every claim cites a source. **[doc]** means taken from upstream docs and not yet traced in code; **[code]** means read in the source.

## 1. Which code runs Qwen4

| Our target | Binary | Source | How the model shape is chosen |
|---|---|---|---|
| UD-Q6_K_XL / UD-Q8_K_XL (GGUF trunk view + pack) | `strata` (`engine/`, built with `-DSTRATA_GEOMETRY=q4_lite`) | `engine/src/core` (46k lines), `engine/src/program/generate.cpp` (27k lines, includes the serve loop and all flags), `engine/src/prefill` (35k), `engine/src/kernels` (31k) | at compile time: `engine/include/strata/core/geometries/q4_lite.hpp` sets n_embd 2048, 40 layers, 16:2 heads, 32 SSM value heads, 256 experts top 8, ff 512, hc rank 256, 1 MTP layer [code] |
| Ultra.strata, Balanced, Compact | `strata-q4-lite` (`engine/src/q4lite`, its own CMake project) | `q4_engine.cu`, `q4_hc.cu`, `q4_moe.cu`, `q4_mtp.cu`, `q4_attn.cu`, `q4_gdn.cu`, `q4_verify_bw.cu`, `q4_prefill_bw.cu`, `q4_main.cpp` (39k lines) | its own loader for the `.strata` format; one GPU (`--device`) [measured E008; code still to read] |

The geometry header calls q4_lite "a synthetic target … not a published model" (`q4_lite.hpp:2`). It matches the published Qwen4-35B-A3B metadata (docs/MODELS.md).
To check: whether everything that differs from the GGUF metadata (compress_ratios, the indexer, PLE n-gram heads) is read at run time.

## 2. Two GPUs today: layer split, which is pipeline parallelism [doc: docs/MULTI_GPU.md]

- **Layers.** They are cut into contiguous ranges, one per card. The last card also runs the output head and the MTP layer, unless pipeline windows move the drafter to card 0.
- **Weights.** Each card loads only its own layers' dense weights by default (`STRATA_STAGE_TRIM`). Each keeps an expert cache for its own layers. The host keeps one shared expert arena, and the CPU computes whatever no card holds.
- **Hand-off.** Once per verify window, through pinned RAM (a few hundred KB). No P2P is needed.
- **Decode.** The stages take turns. `--pipeline-windows 2` lets card 0 start window K+1 (guessing that window K is accepted whole and that its bonus token is the drafted one) while card 1 verifies window K; on a wrong guess it rolls back. This is the measured +10–12% (E006).
- **`auto` placement.** It maximises profiled expert coverage; the faster card goes last.

What follows for us:
- With a split, every card idles for part of each window. Pipeline windows hide part of that only when the guess holds.
- ROADMAP H2 (splitting each layer across both cards) is the structural alternative. Upstream has **no** tensor parallelism on this path. `engine/src/tp/` is NCCL/MPI (302 lines) and still has to be checked for what uses it.

## 2b. The `.strata` host (Ultra/Balanced/Compact) [code]

- **One GPU only.** `q4_main.cpp:224` takes a single `--device`, and `cudaSetDevice(o.device)` is the only device selection (lines 400 and 541). It has no layer split, no peer and no second device.
  - The "EXACT form on two cards" in docs/QWEN4_35B.md §15 means two card *models* (Strix Halo, RX 7900), not two GPUs.
- **Expert format.** `q4_codec.hpp` defines superblocks of 256 weights with a 6-byte header (fp16 D plus 4 u8 sub-scales):
  - codes S1.5 (ternary, 58 B), S2_K (70 B), S3_K (102 B), S4_K (134 B), S5_K (166 B), S6_K (198 B), S8_K (262 B, int8);
  - S2_E8P (a 2-bit E8 lattice codebook with sign bytes).
  - The CPU reference (`q4_moe_cpu.cpp`) and the CUDA kernels (`q4_moe.cu`) decode to the same integers.
- **Elastic experts.** `q4_elastic.hpp`, `--elastic`: the card holds a prefix of the experts and the rest stays in pinned RAM.
- **CPU expert path.** `q4_moe_cpu.cpp` is plain C++, plus AVX2/AVX-512 variants we can't use. That explains E008's 1.9 t/s with 59% of experts on the CPU.
- **For us:** Ultra on two cards needs a multi-device host. That's real work, either in this C++ host or in our engine with native `.strata` loading and new kernels for these codes. It isn't the cheap M1 patch ROADMAP H6 assumed.

## 3. Flags and env not used in baseline B0 (cheap experiments, no code)

| Setting | Claim | Source | Plan |
|---|---|---|---|
| `STRATA_DENSE_F32=1` | sm_61: dense prompt GEMMs via `cublasSgemm` on FP32 copies. **Only for a hard-coded shape list** (2560-column qkv/query/gate, 2560-row outputs: another model's hidden size), `prefill/gemm.cu:972-1010`. Every other shape keeps cuBLAS's FP16-operand call | docs/OLDER_GPUS.md §P40 + code | probably **no effect on Qwen4** (hidden 2048, hc 8192). Check with one A/B; the real opportunity is in §9 |
| `--prefill-pipe R` | layer-split prompt chunking sized for the pipeline | MULTI_GPU.md | prefill A/B, R=1 |
| `STRATA_SPLIT_OVERLAP=1` | overlapped hand-off; "no gain on NVIDIA"; off beside pipeline windows | MULTI_GPU.md | low priority |
| `STRATA_SPLIT_MTP_BATCH=1` | the last card fills the drafter's prompt K/V in batches | MULTI_GPU.md | prefill A/B |
| `layer_split` K sweep | `auto` optimises expert coverage, not time | MULTI_GPU.md | sweep K around auto |
| `--spec 2/3/4`, `--spec-min-p P` | MTP draft depth and confidence; **setup's default is `--spec 4 --spec-min-p 0.5`**, while B0 ran `--spec 3` | DETAILS.md §Draft layer | decode A/B |
| `split_skip_if_fits` | one card only, if everything fits | MULTI_GPU.md | no: Q6 doesn't fit on one card |

## 4. sm_61 work already upstream [doc: docs/OLDER_GPUS.md §P40]

All on by default on cc 6.1, and all bit-identical to what they replace:
- wide dequantisation (Q4_K/Q5_K/Q6_K/IQ4_XS);
- "expert mode 8" layout for VRAM experts;
- the interleaved small-batch matvec with a P40 tuning table (`kIlRows_61`).

M0.3 must trace these and check that the P40 table suits a P5000 (similar SM count, different clocks and memory).

## 5. Determinism (matters for CORRECTNESS L4)

- **Greedy output differs run to run** on CPUs without AVX-512, unless `STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=0` (and `--prompt-cache 0 --adapt-swaps 0 --pcie-frac 0`) [doc: OLDER_GPUS.md].
- So the oracle must run with these settings. Smoke comparisons without them can show harmless divergence.

## 6. Built-in profiling

- **What to set:** `STRATA_DECODE_TIMING=1` and, for the GPU side, `STRATA_VERIFY_PROFILE=1`, which slows decode a little.
- **What it prints:** after each request the engine log gets a `strata decode timing:` line and a `strata decode GPU stages (ms/window):` line [doc: DETAILS.md:372].
  - Serial loop: `adapt wait + verify + commit/emit + draft + adapt join + other` (host wall times, averaged per window).
  - The pipelined loop (`--pipeline-windows 2`) keeps the older `ms/window = verify ...` line [doc].
  - Implementation: `generate.cpp:23324`, the struct `DecSnap` (wait, pool, host, plan, actq, jobs, run, misses, entries, hits, pcie) [code].
- **Pipeline-windows invariant:** every emitted token is the serial loop's, bit for bit with `STRATA_IQ_MT_MIN=1` (`generate.cpp`, comment at the pipelined decode block) [code comment]. That makes it a usable oracle property.
- **Prefill:** `STRATA_PREFILL_TIMING=1`.

## 7. Decode window: graphs and syncs [code, static count only]

- **Graphs.** Verify windows are recorded and replayed as CUDA graphs: `Verifier::record_window` (`core/verify.cpp:1702`), `Verifier::capture` (:4212), `capture_commit` (:4388).
- **Static counts** of sync and graph calls:

  | File | stream/device syncs | graph launches | async copies | event syncs/waits |
  |---|---|---|---|---|
  | `core/verify.cpp` | 29 | 16 | 15 | 26 |
  | `core/mtp.cpp` | 13 | 11 | 8 | 4 |
  | `program/generate.cpp` | 72 | 2 | 27 | 9 |

- **For H3:** "add CUDA graphs" is already done upstream. What's left to measure is the host time *between* graphs: commit, draft, adapt and the stage hand-off. The `STRATA_DECODE_TIMING` run (M0.5) measures it.

## 8. PLE table (Qwen4 GGUF path) [code, partial]

- **Lookup.** The table comes from `--ple-gguf`. If that file is a PLE-only table, it is appended to `native_dense_gguf` (`generate.cpp:5577-5636`, `kernels::ple_gguf_table_only`). Row indices come from 3-gram hashing (`kernels/ngram.cpp:97-106`, `ngram_mixed` / `ngram_rows`): 16 heads, so 16 rows of 128 dims per token, Q8_0 at 136 B per row.
- **Per-token traffic.** About 2.2 KB per token, scattered over 16 random pages, so decode doesn't care.
  - Prefill: 32K tokens means about 512K random row reads. Whether those hit RAM, the page cache or the SSD decides the cost.
  - To do: confirm the residency mode (mmap or a copy in RAM) from the engine's RSS and page-cache behaviour during a long cold prefill.
- **Not this path:** `engine/src/ngram/ple_reader.*` is an O_DIRECT SSD reader with a row cache, built for a different, 320M-row table (another model). The Qwen4 GGUF path doesn't use it, as far as the call sites show.
- **H8 priority is low for decode.** It is possibly relevant for cold 128K–256K prefill.

## 9. Dense prompt GEMMs on Pascal [code: `prefill/gemm.cu:972-1010` comment]

- **Current path.** Upstream's dense prefill projections use cuBLAS with FP16 operands and FP32 sums. On sm_61, cuBLAS picks between two Maxwell kernels, `maxwell_sgemm_fp16_64x64` and `_32x128`. For most chunk sizes it picks the slow one: **4.3–4.6 TFLOPS vs 7.6**.
- **Alternative.** `cublasSgemm` on FP32 copies (`maxwell_sgemm_128x64`) reached 8.4–9.8 TFLOPS on a P40 for T ≥ 512.
- **For us (H5).**
  - Measure which kernel cuBLAS 12.9 picks for Qwen4's actual dense shapes (qkv 2048→8192, ssm_out 4096→2048, hc projections 8192↔256, the output head) at our prefill chunk sizes.
  - Measure the FP32 route against it.
  - This is cheap to test in a microbenchmark with no engine changes (M0.2 follow-up `bench/hw/gemm_shapes.cu`).

## 10. sm_61 decode kernels and the benchmarks we can reuse [code]

- **Small-batch matvec.** `kernels/cuda/native_mmvq.cu:3986` has `kIlRows_61`, an interleaved-rows table "read off `mmvq_il_parity --bench --emit-table` on a Tesla P40". For each format (IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K) and column count (1-5 tokens) it chooses how many rows each warp handles. It is bitwise equal to `native_mmvq`. Example: Q6_K 12288x2560 at 4 columns, 189 → 127 µs.
  - Q8_0 (our Q8 experts and all of Q6's dense weights) is **not** in the table.
  - The P40 has 30 SMs and the P5000 has 20, so the table may not carry over. Re-run `mmvq_il_parity --bench --emit-table` on the P5000 (cheap, M1).
- **Expert layout.** `STRATA_EXP_MODE` (mode 8 = fused gate+up+SwiGLU+q8_1 and a down layout, the "expert mode 8" of OLDER_GPUS.md) against the CUDA layout. They differ in summation order, so the bits differ between modes (`native_grouped_parity.cpp:622`).
- **Reusable microbenchmarks** (built with `-DSTRATA_BUILD_TESTS=ON`): `native_expert_bench` runs grouped experts on real GGUF rows, bit-for-bit across modes. Also `q8_gemv_bench`, `b6_mmvq_bench`, `expdec_bench`, `router_chain_bench`, `tq_pascal_bench`. These are the reference numbers our M5 kernels must beat on the same shapes.

## To do

- [ ] Trace the decode verify-window loop: `program/generate.cpp` → `core/verify.cpp` (7.8k lines) → kernels. Count host syncs and graph launches per window.
- [ ] MTP: `core/mtp.cpp` (3k lines) and the draft vocab.
- [ ] Prefill: `engine/src/prefill`; the MMQ path, chunking, the CPU share.
- [ ] Expert cache, arena and adaptive swaps; the `expert-profile-40x256.bin` format.
- [~] PLE lookup path: call sites traced (§8); residency still to confirm.
- [ ] KV int8, `--kv-resident 32768` and paging beyond it; checkpoints and prefix cache.
- [ ] `.strata` host: format, why it's single-GPU, what keeps the experts on the CPU.
- [ ] `engine/src/tp`, `engine/src/mgpu`: who uses them.
- [ ] Bit-exactness claims we can reuse as oracle properties.
