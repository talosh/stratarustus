# Project brief (owner-supplied, 2026-12-09)

The owner's original brief is reproduced below word for word. Where they differ, the **owner scope amendments** come first and override it.

## Owner scope amendments

| # | Date | Amendment |
|---|---|---|
| A1 | 2026-12-09 | The machine has **two** Quadro P5000s. The optimisation target is Qwen4-35B-A3B **UD-Q6_K_XL**, **UD-Q8_K_XL** or **Ultra.strata** (+ PLE-Q8_0) running on **both** cards. The brief's "rely on one P5000" wording is superseded. |
| A2 | 2026-12-09 | Upstream Strata is kept as a gitignored reference checkout (`upstream/strata`), pinned by `UPSTREAM.lock`, with local patches in `patches/upstream/`. This repository does not carry upstream's Git history. Upstream history stays available in the checkout, and attribution is in `THIRD_PARTY_NOTICES.md`. |
| A3 | 2026-12-09 | Planning and documentation live in the repository's `.md` files, written so that an independent agent can review the work and continue it. |

Pending owner decision: which of the three model targets to implement first (see STATUS.md).

---

# Project: Hardware-specialised Rust inference engine for Westmere and Pascal

## 1. Mission

Fork the Strata inference engine:

https://github.com/Niko1221/Strata/

Develop a minimal, aggressively hardware-specialised LLM inference engine, primarily written in Rust, for running Qwen4-35B-A3B on a dual-socket Apple Mac Pro 5,1 equipped with an NVIDIA Quadro P5000.

The primary objective is to achieve the maximum practically attainable prompt processing and autoregressive generation performance on this exact hardware configuration.

This is not a general-purpose inference engine. Do not compromise performance or implementation simplicity to accommodate unrelated CPU architectures, modern NVIDIA GPUs, other operating systems or alternative accelerator backends.

Treat this project as both an engineering implementation and an experimental performance research programme.

## 2. Target hardware

Primary execution environment:

- Apple Mac Pro 5,1.
- Linux, currently expected to be Ubuntu 24.04.
- Dual Intel Xeon X5680, Westmere-EP.
- 12 physical cores and 24 logical threads in total.
- Approximately 117 GiB of usable DDR3 system RAM.
- Two CPU sockets with separate memory controllers.
- No AVX, AVX2, AVX-512, FMA or F16C.
- SSE2, SSSE3, SSE4.1 and SSE4.2 available.
- NVIDIA Quadro P5000, Pascal GP104.
- CUDA compute capability 6.1.
- 16 GB GDDR5X VRAM.
- Approximately 288 GB/s theoretical GPU memory bandwidth.
- DP4A integer dot-product instructions.
- No Tensor Cores.
- Very limited native FP16 arithmetic throughput.
- PCIe 2.0 platform.
- CUDA Toolkit 12.x, preferably 12.9, subject to compatibility with the installed driver.

Do not blindly assume the hardware configuration is exactly as described. Inspect and record the actual hardware, software, available memory, CPU instruction sets, NUMA topology, GPU affinity and negotiated PCIe link.

The P5000 is the primary target. Do not rely on other GPUs being available.

## 3. Fundamental design principles

The final runtime must be primarily Rust.

Use Rust for:

- Model loading and validation.
- Memory ownership and allocation.
- NUMA placement.
- CPU SIMD kernels.
- Execution scheduling.
- Qwen4 model orchestration.
- CUDA integration.
- Expert cache management.
- Tokenisation and sampling.
- Context and recurrent-state management.
- Speculative decoding orchestration.
- CLI and minimal HTTP service.
- Benchmarking and diagnostics.

Use native CUDA C/C++ for GPU kernels where necessary. Compile ahead of time specifically for SM 6.1 and expose a narrow, well-defined interface to Rust.

Do not force GPU kernels to be written in Rust merely for language purity.

Temporary C/C++ integration with the existing Strata engine is acceptable during development and migration. The final runtime must not merely be a Rust wrapper around the original inference engine.

Prefer direct, simple implementations, explicit memory layouts, static dispatch in hot paths and predictable ownership.

Avoid unnecessary abstraction layers, heavyweight tensor frameworks, generic computational graph frameworks and runtime overhead.

## 4. Study the upstream project before implementation

Clone and inspect the current Strata repository. Record and pin the exact upstream commit.

Read the source, documentation, model preparation tools, relevant pull requests, performance reports and parity tests.

Pay particular attention to:

- `AGENTS.md`
- `docs/QWEN4_35B.md`
- `docs/OLDER_GPUS.md`
- `docs/SOURCE_INSTALL.md`
- `docs/DETAILS.md`
- `docs/QUANTS.md`
- `engine/`
- Existing Qwen4 `q4_lite` geometry.
- The specialised Qwen4 pack engine.
- Existing SSE4.2 and non-AVX CPU paths.
- Existing Tesla P40 SM 6.1 optimisation work.
- Quantised expert kernels.
- Expert weight layouts.
- Native expert routing and CPU fallback.
- CPU/GPU asynchronous execution.
- GGUF conversion and packing.
- PLE and n-gram embeddings.
- Attention and recurrent-state implementations.
- Expert profiling and cache management.
- KV quantisation and streaming.
- CUDA Graphs.
- MTP and other speculative decoding implementations.
- Prefix reuse and context checkpointing.

Trace the actual execution paths through the source. Do not infer the architecture solely from documentation.

Determine which components are worth porting, which should be retained temporarily and which should be replaced.

Preserve the upstream Git history, MIT licence, attribution and all applicable third-party notices.

Keep the original upstream implementation available as a reproducible reference.

## 5. Remove unnecessary functionality

The project is a headless inference engine.

Remove from the active runtime and build:

- Desktop applications.
- Graphical interfaces.
- Interactive terminal applications.
- Web interfaces.
- Application update mechanisms.
- Installation wizards.
- Model discovery interfaces.
- Cloud integrations.
- Windows-specific infrastructure.
- macOS-specific inference infrastructure.
- Metal, HIP, SYCL, Vulkan and other accelerator backends.
- Model architectures unrelated to the initial Qwen4 target.

Retain relevant model-conversion tools, reference implementations and test infrastructure until replacements are validated.

Do not remove useful computational infrastructure merely because it is currently implemented in another language.

No production dependency on Python or Node.js should remain. Offline conversion or validation tools may temporarily use Python where justified.

## 6. Model support

The initial target is Qwen4-35B-A3B.

The exact model variant and quantisation will be selected by the project owner.

Do not independently commit the project to a particular quantisation or download multiple large models without checking the available model files, storage budget and owner-approved download policy.

Inspect candidate models, including:

- Official GGUF variants.
- Unsloth UD variants.
- ISTA-DASLab GSQ-RCO variants.
- Strata Compact, Balanced and Ultra packs.
- Other compatible formats only where technically justified.

Produce a recommendation identifying:

- Model and embedding table size.
- Quantisation formats actually used by each tensor.
- Estimated CPU and GPU memory requirements.
- Expected expert residency.
- Required kernels.
- Potential performance bottlenecks.
- Expected quantisation-quality trade-offs.
- MTP compatibility.

Implement the initially selected variant correctly before expanding quantisation coverage.

Derive architectural constants from the pinned model metadata and trusted reference implementation.

Correctly support all required Qwen4 operations, including routed and shared experts, hybrid attention, recurrent state, sparse attention, gating, PLE/n-gram embeddings, output processing and model-specific chat templating.

Do not substitute an approximate architecture for the actual Qwen4 implementation.

Initial scope is text inference. Multimodal support is not required, but all text-path components of the multimodal checkpoint must be preserved where required.

## 7. Phase zero: hardware characterisation

Before significant implementation work, create a reproducible hardware characterisation suite.

Inspect:

- `lscpu`
- `lscpu -e`
- `numactl --hardware`
- `/proc/cpuinfo`
- `lspci -vv`
- `nvidia-smi -q`
- `nvidia-smi topo -m`
- CUDA compiler and runtime versions.
- GPU PCIe bus identifiers and NUMA affinity.

Measure:

- Local memory bandwidth on each CPU socket.
- Remote NUMA memory bandwidth.
- Combined memory bandwidth.
- Local and remote memory latency.
- CPU cache characteristics.
- SSE integer and floating-point throughput.
- Optimal physical-core and SMT worker counts.
- Host-to-device and device-to-host transfer bandwidth.
- Pageable versus pinned-memory transfer bandwidth.
- PCIe transfer latency at different transfer sizes.
- Simultaneous bidirectional transfers.
- GPU memory bandwidth.
- FP32 throughput.
- DP4A throughput.
- CUDA kernel launch overhead.
- CUDA Graph launch overhead.
- Sustained GPU clocks and thermal behaviour.

Measure actual performance rather than relying on theoretical hardware specifications.

Store results in machine-readable files.

Use these measurements to initialise the execution cost model.

Do not change system services, kernel settings, GPU power limits, clocks, fan controls, firmware or boot configuration without explicit authorisation.

## 8. Establish the reference baseline

Build and run the pinned original Strata implementation using its non-AVX CPU and CUDA 12 paths.

Investigate the experimental Pascal build switches and Qwen4 geometry selection.

Use existing SM 6.1 implementations before attempting custom replacements.

Test an equivalent llama.cpp build where the same model variant is supported.

Record:

- Exact Git commits.
- Compiler and dependency versions.
- Build flags.
- Model checksums.
- Model configuration.
- Context and batch settings.
- Expert cache configuration.
- CPU affinity.
- RAM and VRAM utilisation.
- Prompt and generation throughput.
- Time to first token.
- Inter-token latency.
- Numerical correctness.

If the original engine fails on the actual hardware, diagnose the incompatibility and create the smallest isolated patch required for a functional baseline.

Distinguish an unmodified upstream baseline from a compatibility-patched baseline.

Do not hide compatibility failures or use incomparable configurations to claim improvements.

## 9. Dedicated Westmere CPU backend

Implement highly optimised CPU kernels designed specifically for Westmere.

Do not treat SSE as a degraded fallback path.

Investigate:

- SSE2, SSSE3, SSE4.1 and SSE4.2 intrinsics.
- PSHUFB-based quantisation decoding and lookup.
- PMADDUBSW and PMADDWD integer dot products.
- INT32 accumulation.
- Quantisation-specific packed layouts.
- Activation-vector reuse.
- Multi-row processing.
- Multi-token expert processing.
- Loop unrolling.
- Instruction-level parallelism.
- Cache blocking.
- Software prefetch.
- Aligned loads.
- Reduced horizontal reductions.
- Efficient packed-weight decoding.
- Scalar fallback kernels for reference and validation.

Prove that saturating integer instructions cannot introduce unintended overflow or numerical corruption. Test adversarial operand ranges.

Start with Rust intrinsics and inspect the emitted assembly. Introduce handwritten assembly only when profiling demonstrates a meaningful improvement opportunity.

Investigate lossless repacking of frequently used expert weights into a CPU-specific layout.

Since system RAM is abundant, consider trading memory capacity for reduced decoding complexity and faster execution.

Compare original compressed layouts against repacked INT8 or nibble-oriented layouts.

Include repacking time, additional memory consumption and memory bandwidth in the analysis.

Any lossy conversion must be explicit, separately tested and never silently enabled.

Compile the complete runtime and native dependencies for a non-AVX target. Audit dependencies for unguarded unsupported instructions.

## 10. NUMA-aware execution

Design a dedicated dual-socket execution subsystem.

Implement:

- Persistent per-socket worker pools.
- Explicit CPU affinity.
- NUMA-aware memory allocation.
- First-touch placement.
- Per-socket weight arenas.
- Per-socket scratch buffers.
- Local task queues.
- Controlled cross-socket work stealing.
- Minimal cross-socket synchronisation.
- Local activation preparation.
- NUMA-aware pinned GPU staging buffers.

Measure physical-core-only execution against SMT execution.

Investigate assigning complete experts to individual NUMA nodes versus distributing rows of an individual expert across both sockets.

Where practical, move small activation vectors to locally resident weights instead of moving large weight matrices.

Consider replicating small, frequently accessed read-only tensors across sockets.

Experiment with distributing or replicating the PLE embedding table according to capacity, bandwidth and actual access patterns.

Investigate huge pages and memory locking selectively. Do not assume they are beneficial.

Do not lock all available system memory or leave the operating system without sufficient memory headroom.

The GPU submission thread and GPU transfer buffers should be placed according to measured topology, rather than a hardcoded assumption about PCIe locality.

## 11. Dedicated Pascal CUDA backend

Build a CUDA backend optimised specifically for GP104 and SM 6.1.

Use CUDA 12.x. Do not introduce a CUDA 13 build dependency.

Prioritise:

- DP4A integer dot products.
- INT8 activation quantisation.
- INT32 accumulation.
- FP32 scaling and accumulation where appropriate.
- Compact quantised weight storage.
- Coalesced global memory access.
- Vectorised memory operations.
- Warp shuffle reductions.
- Efficient shared-memory use.
- Reduced register pressure.
- Kernel fusion.
- Persistent GPU buffers.
- CUDA Graphs where practical.
- Asynchronous stream scheduling.

The P5000 has no Tensor Cores and weak native FP16 arithmetic throughput. Do not reuse modern tensor-core-oriented implementations without evaluating their actual behaviour.

Use FP16 as a storage format where beneficial, with arithmetic selected according to measured performance and correctness.

Implement or optimise the following kernel families:

- Quantised matrix-vector multiplication.
- Quantised matrix-matrix multiplication.
- Dense projections.
- Expert gate and up projections.
- Expert down projections.
- SwiGLU.
- RMSNorm.
- Router and top-k selection.
- Attention.
- Recurrent-state updates.
- Quantised KV operations.
- Output projection and sampling where beneficial.

Study and reuse existing upstream SM 6.1 expert layouts and kernels where appropriate.

Use cuBLAS FP32 SGEMM as an important performance reference.

For large prefill workloads, compare direct quantised computation with temporary dequantisation followed by dense FP32 computation.

For generation, prioritise direct compact-weight processing and low dispatch overhead.

Autotune launch geometry, tile sizes, warp assignment, register use, shared-memory layouts and batch-size crossover points.

Store tuning results in versioned hardware-specific profiles.

Do not optimise solely for synthetic GEMM dimensions. Benchmark actual Qwen4 tensor shapes.

## 12. Hybrid CPU/GPU expert scheduler

Develop a hardware-aware expert scheduler as a central component of the runtime.

The GPU should preferentially retain:

- Frequently used shared model tensors.
- Attention and recurrent-state computation where beneficial.
- Routing weights.
- Shared experts.
- Frequently selected routed experts.
- Appropriate KV and recurrent-state buffers.
- Output projection.
- MTP weights when enabled and beneficial.

System RAM should retain:

- Cold expert weights.
- CPU-specific packed expert representations.
- PLE/n-gram embedding tables.
- Context state that cannot efficiently fit into VRAM.
- Appropriate GPU staging buffers.

For every non-resident expert, consider:

1. Compute on the owning CPU socket.
2. Transfer quantised weights to the GPU and compute there.
3. Group tokens requiring the same expert.
4. Reuse an already staged expert.
5. Change cache placement when future reuse justifies migration.

Build an empirical execution-cost model based on:

- Quantisation format.
- Expert dimensions.
- Number of tokens assigned to the expert.
- CPU socket and worker availability.
- GPU queue availability.
- PCIe bandwidth and transfer latency.
- NUMA access cost.
- Cache residency.
- Expected expert reuse.
- Potential overlap with other computation.

Optimise the critical path of the entire layer rather than individual operation throughput in isolation.

Ensure correct dependencies between CPU and GPU tasks.

Never consume an expert result before its computation completes.

Avoid unnecessary device synchronisation, global barriers and weight transfers.

Implement separate scheduling policies for prefill, ordinary generation and speculative verification.

Collect per-layer and per-expert statistics.

Investigate static profiles, adaptive caching, frequency-based placement and reuse-aware eviction.

Optimise placement according to measured time saved, not merely the number of expert cache hits.

## 13. PLE and n-gram embedding optimisation

Exploit the large system RAM capacity.

Investigate fully RAM-resident embedding tables to remove storage access from the steady-state inference path.

Measure:

- Original memory-mapped representation.
- Explicitly populated memory.
- NUMA-interleaved placement.
- NUMA-partitioned placement.
- Replicated frequently accessed rows.
- Batched lookup.
- Software prefetch.
- Quantised row decoding.
- Overlapping lookups with independent computation.
- Efficient transfer of only the required embedding vectors to the GPU.

Preserve the exact mathematical semantics of the selected model's embedding operations.

Do not approximate or omit model components for performance.

## 14. Independent prefill engine

Prompt processing is a primary optimisation target.

Implement a specialised prefill execution path rather than repeatedly invoking the single-token generation path.

Investigate:

- Adaptive prompt chunk sizes.
- Grouped expert GEMM.
- Sorting token assignments by expert.
- Reusing dequantised matrices across tokens.
- Double-buffered expert staging.
- Overlapping CPU and GPU computation.
- Asynchronous transfers.
- Chunked attention.
- Recurrent-state batching.
- Fused projections.
- Batch-aware CPU/GPU placement decisions.
- Large-batch FP32 SGEMM.
- Direct quantised matrix-matrix kernels.

Evaluate chunk sizes from small batches to several thousand tokens, subject to available memory.

Determine the crossover points at which different algorithms become beneficial.

Optimise cold prompt processing, not merely artificially favourable cached-prefix benchmarks.

## 15. Independent generation engine

Generation is the second primary optimisation target.

Implement a dedicated low-latency generation execution path.

Investigate:

- Quantised matrix-vector kernels.
- Low-overhead kernel submission.
- Persistent scratch buffers.
- CUDA Graph capture and replay.
- Reduced host/device synchronisation.
- Efficient routing.
- Concurrent CPU and GPU expert computation.
- Quantisation-specific expert fusion.
- Low-overhead sampling.
- GPU-side operations that avoid unnecessary host transfers.
- Reuse of intermediate activations.

Minimise latency at every sequential layer boundary.

Profile the complete critical path for a generated token.

Determine whether generation is primarily limited by CPU expert processing, GPU weight bandwidth, PCIe transfers, kernel dispatch, attention or synchronisation.

Optimise the largest measured bottleneck first.

## 16. Long-context inference

Implement native Qwen4 context handling.

Initial correctness target: 32K tokens.

Principal long-context performance target: 256K tokens.

Investigate native context lengths up to approximately one million tokens after the principal target is stable.

Support:

- Correct sparse and hybrid attention.
- Recurrent-state persistence.
- Incremental prefill.
- Prefix caching.
- Context checkpoints.
- Exact token-prefix matching.
- KV memory management.
- Quantised KV formats.
- Dynamic VRAM budgeting.
- Optional host-resident context storage.
- Efficient context restoration.
- Cancellation and cleanup.

Correctly account for model identity, tokenizer, quantisation, token positions, chat template, recurrent state, KV state and all relevant configuration when reusing cached context.

Never reuse incompatible or incomplete context state.

Measure the trade-off between KV residency and expert residency.

Expose configurable VRAM headroom to allow the user to reserve GPU memory for other workloads.

## 17. Speculative decoding

After ordinary inference is correct and optimised, implement and investigate:

- Native Qwen4 MTP.
- Prompt lookup speculative decoding.
- Additional speculative methods only where compatible with the hardware.

Verify every speculative token against the target model.

Preserve the intended sampling distribution where sampled speculative decoding is supported.

Implement correct rollback of KV cache, recurrent state, token positions and sampling state when drafts are rejected.

Experiment with adaptive draft widths and cost-aware speculation.

Measure:

- Draft acceptance rate.
- Accepted tokens per verification pass.
- Drafter cost.
- Verification cost.
- Additional VRAM usage.
- Impact on expert residency.
- Net generation performance.

Do not assume speculation is always beneficial on this hardware.

Disable it automatically or through configuration when measured cost exceeds the benefit.

Do not prioritise porting complex modern speculative architectures before basic MTP is working.

## 18. Minimal runtime interface

Provide a small headless command-line application and an optional minimal Rust HTTP server.

Proposed commands:

- `strata-wm doctor`
- `strata-wm inspect-model`
- `strata-wm prepare-model`
- `strata-wm run`
- `strata-wm serve`
- `strata-wm bench`
- `strata-wm tune`
- `strata-wm profile`

Provide a minimal OpenAI-compatible API:

- `/v1/models`
- `/v1/chat/completions`
- Streaming responses.
- Cancellation.
- Health endpoint.
- Basic performance diagnostics.

Correctly support Qwen4 chat templating, thinking controls and model-supported tool-call formatting where required.

Optimise initially for one active inference session. Concurrent multi-user throughput is not the primary objective.

Bind the service to localhost by default.

Do not add a graphical interface.

Expose explicit configuration for:

- Model path.
- Embedding table path.
- CPU worker count.
- NUMA policy.
- GPU device.
- VRAM budget and reserved headroom.
- RAM budget.
- Expert residency policy.
- Maximum context.
- Prefill chunk size.
- KV format.
- Speculative decoding.
- Prefix caching.
- Profiling and logging.

Use a simple versioned TOML configuration format.

## 19. Correctness and validation

Correctness is mandatory.

Maintain a reference execution path throughout development.

Develop:

- Scalar CPU reference kernels.
- Quantisation decoding tests.
- SIMD parity tests.
- CUDA kernel parity tests.
- Tensor-level comparison tests.
- Layer-level comparison tests.
- Logit comparison tests.
- Expert routing comparison.
- Recurrent-state comparison.
- KV cache consistency tests.
- Prefix cache tests.
- Speculative verification tests.
- Long-context retrieval tests.
- End-to-end generation tests.

Use deterministic inputs and fixed seeds.

Compare against the original Strata implementation and llama.cpp where appropriate.

Establish numerical acceptance thresholds before optimising.

Assess maximum absolute error, relative error, cosine similarity, KL divergence, top-k agreement, greedy-token agreement and downstream model quality as appropriate.

Do not demand unnecessary bitwise equality where floating-point operation ordering legitimately differs, but investigate and document every material discrepancy.

Maintain separate reference, validated-optimised and experimental-lossy execution modes where necessary.

The default mode must not silently degrade model quality.

## 20. Performance methodology

Develop a reproducible benchmark suite before substantial optimisation.

Benchmark:

- Cold prefill at 512, 2K, 8K, 32K, 64K, 128K and 256K tokens.
- Warm incremental prefill with several prefix reuse ratios.
- Generation of 128, 512 and 2,048 tokens.
- Generation at several existing context lengths.
- Coding, reasoning, prose and structured output workloads.
- Representative long-running agent sessions.
- CPU-only expert kernels.
- GPU-only kernels.
- Hybrid execution.
- Different expert residency budgets.
- Different NUMA policies.
- Different CPU worker counts.
- Different speculative decoding widths.

Record:

- Prompt tokens per second.
- Generation tokens per second.
- Time to first token.
- Median and tail inter-token latency.
- Peak RAM and VRAM.
- CPU and GPU utilisation.
- CPU and GPU execution time.
- PCIe bytes transferred.
- NUMA traffic.
- Expert cache hit rate.
- CPU/GPU queue waiting.
- Synchronisation time.
- GPU temperature, power and clocks.
- Numerical and quality validation results.

Use multiple repetitions and interleaved A/B measurements.

Control warmup, thermal conditions, model configuration, prompt tokens and hardware availability.

Separate model loading time from steady-state inference.

Store raw measurements and resolved run configurations in versioned benchmark directories.

Never report a speed improvement that was obtained by silently changing quantisation, context length, sampling behaviour or model quality.

Use both real inference workloads and microbenchmarks. Microbenchmark improvements must be validated end to end.

Use `perf`, compatible NVIDIA profiling tools, CUDA events, generated assembly and SASS inspection where available.

## 21. Optimisation research loop

Operate autonomously within the approved project environment.

For every meaningful optimisation:

1. Identify the current bottleneck.
2. Formulate a specific hypothesis.
3. Define a correctness and performance test.
4. Implement the smallest useful experiment.
5. Run the experiment.
6. Compare against the existing baseline.
7. Retain improvements that are reproducible.
8. Revert or isolate unsuccessful experiments.
9. Record the result and reasoning.
10. Select the next bottleneck.

Do not accumulate speculative optimisations without evidence.

Prioritise the largest end-to-end performance improvements.

Investigate interactions between individually successful changes.

Maintain an experiment ledger containing both successful and unsuccessful hypotheses.

Do not repeatedly investigate failed ideas unless new evidence justifies another experiment.

Avoid optimising exclusively for a small set of familiar prompts. Reserve independent evaluation workloads to detect overfitting of expert profiles and scheduling heuristics.

## 22. Implementation milestones

M0: Hardware audit, upstream source audit, model inventory and reference benchmark.

M1: Minimal headless Strata fork with a working Qwen4 configuration.

M2: Rust project infrastructure and temporary reference-engine integration.

M3: Native Rust model loading, orchestration and validated Qwen4 execution.

M4: Dedicated Westmere quantised CPU kernels.

M5: Dedicated SM 6.1 CUDA kernels.

M6: NUMA-aware memory and execution subsystem.

M7: Hardware-aware hybrid expert scheduler.

M8: Specialised prefill optimisation.

M9: Specialised generation optimisation.

M10: Long-context and prefix-cache optimisation.

M11: Validated speculative decoding.

M12: Native extended context investigation.

M13: Minimal production API and runtime stability.

M14: Final systematic optimisation campaign and reproducible performance report.

Every milestone must have concrete deliverables, correctness tests, benchmark results and a working Git checkpoint.

Reorder individual implementation tasks where justified by profiling, but preserve the overall project objectives.

## 23. Project management and documentation

Maintain:

- `AGENTS.md` — persistent engineering instructions.
- `ROADMAP.md` — implementation milestones.
- `ARCHITECTURE.md` — runtime architecture.
- `HARDWARE.md` — measured machine characteristics.
- `EXPERIMENTS.md` — experiment ledger.
- `BENCHMARKS.md` — performance results.
- `CORRECTNESS.md` — validation methodology.
- `STATUS.md` — current state, blockers and next actions.
- `HANDOVER.md` — sufficient information for another coding model to resume work.
- Versioned hardware and model configurations.

Keep documentation concise, factual and synchronised with implementation.

Commit validated milestones.

Preserve the user's existing unrelated repositories, model files, data and running services.

Do not modify the existing production Strata installation. Build and test the fork in an isolated project directory.

Do not commit model weights, API credentials or large generated benchmark artefacts to Git.

## 24. Success criteria

Success is not measured by the number of lines rewritten in Rust.

The final result must:

- Correctly execute the selected Qwen4-35B-A3B variant.
- Run natively on Westmere without unsupported CPU instructions.
- Run CUDA kernels compiled specifically for the P5000.
- Use both CPU sockets efficiently.
- Exploit abundant system RAM.
- Minimise unnecessary PCIe traffic.
- Achieve high GPU utilisation where computationally appropriate.
- Demonstrate reproducible performance improvements over the reference engines at equivalent model quality.
- Support useful long-context agent workloads.
- Provide a minimal stable headless runtime.
- Avoid unnecessary production dependencies.
- Remain straightforward to inspect, profile and extend.

Do not invent absolute tokens-per-second targets before obtaining a credible baseline.

Develop performance targets from measured hardware limits and observed bottlenecks.

The ultimate goal is to approach the practical performance ceiling of this specific machine.

## 25. Immediate instructions

Begin with M0.

Do not immediately rewrite the engine.

First:

- Inspect the existing environment and available hardware.
- Clone and pin upstream Strata.
- Audit its actual Qwen4 execution paths.
- Identify existing Westmere and Pascal support.
- Inventory available model files.
- Identify the exact model formats worth supporting initially.
- Develop the hardware microbenchmark suite.
- Establish a working reference build if possible.
- Produce the initial architecture and implementation roadmap.
- Report measured performance, compatibility issues and the most promising optimisation opportunities.

Where model selection prevents full inference testing, continue with source analysis, hardware characterisation and representative tensor-shape microbenchmarks.

Request the owner's model selection before committing to the first complete model-specific implementation.

Once the initial model variant is selected, proceed autonomously through the roadmap, using correctness and measured performance as the primary decision criteria.

Be experimental, technically rigorous and aggressive about optimisation, but conservative about unverified performance claims.
