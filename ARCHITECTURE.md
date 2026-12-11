# ARCHITECTURE

The Rust Q6 decode engine splits layers across the two cards at K=21, with all weights resident. `wm-engine` loads the GGUF tensors and `wm-cuda` runs the sm_61 kernels. By default dense Q8_0 weights use the GGUF layout. With `WM_Q8_PLANES=1`, T=1 DP4A projections in the layer-split engine load aligned quant and scale planes of the same total size (E035). The current kernel inventory and validation coverage are in `docs/M3_KERNELS.md`. The broader workspace layout below is planned.
The upstream design is written up separately in `docs/UPSTREAM_AUDIT.md` (M0.3).

The Q6 tensor-parallel path processes headless prompt rows in chunks of up to 256. Each device stream reuses one scratch allocation for PLE and mixer projections, mixer outputs, and the later per-pair expert outputs. The compatibility API runs the pinned upstream Python server for tokenization and chat formatting and drives the Rust engine over its line protocol.

## Layout (planned)

```
crates/
  wm-core/    model metadata (GGUF + .strata readers), Qwen4 constants from the file metadata,
              versioned TOML config, tokenizer, sampling, chat template
  wm-cuda/    FFI to sm_61 kernels in kernels/*.cu (nvcc 12.9 -arch=sm_61, AOT, via build.rs);
              streams, events, graphs, per-card memory pools
  wm-cpu/     SSE4.2 kernels (std::arch, target-cpu=westmere) + scalar reference versions
  wm-sched/   expert placement + CPU/GPU cost model, per-mode policies (prefill / decode / verify)
  wm-engine/  Qwen4 forward: hybrid attention + recurrent state, MoE (routed + shared), PLE/n-gram,
              MTP draft/verify with rollback, KV + prefix cache
  wm-bench/   hardware suite + inference benchmarks, writes bench/runs/<id>/
  strata-wm/  CLI: doctor, inspect-model, prepare-model, run, serve, bench, tune, profile
kernels/      CUDA C++ sources
config/       models/*.toml, tuning/p5000-*.toml, hw/*.toml (measured)
bench/        hw/ scripts, prompts/, runs/ (results; raw/ gitignored)
patches/upstream/, tools/, upstream/ (gitignored reference)
```

## Principles

- One machine, so dispatch is static.
- No general tensor framework and no compute graph library.
- Memory layout is explicit; the hot paths allocate nothing.
- GPU code is CUDA C++ behind a narrow C ABI (`extern "C"`, plain pointers plus sizes). Rust owns every allocation and every ordering between streams and events.
- Each optimised kernel keeps a reference version next to it, which the tests compare against.

## Two-card execution (central open design question, ROADMAP H1/H2)

| Option | Decode | Prefill | Cost |
|---|---|---|---|
| Layer split (upstream today) | cards take turns; one idles | can pipeline across chunks | simple; 1 activation hop between the halves |
| Split within each layer (tensor + expert parallel) | both cards read their half of every layer at once | both busy | dense projections split by heads/groups/halves, experts split by id; about 2 card-to-card exchanges per layer (32 KB fp32; P2P available, ~25 µs measured without peer access enabled) |
| Hybrid | in-layer split for decode/verify, layer pipeline for prefill | — | two weight placements, more VRAM |

Routed experts are only about 25% of per-token bytes (docs/MODELS.md), so splitting experts alone can't parallelise decode. The choice waits on the M0.2 PCIe exchange latency.

## Embeddings service (`crates/strata-embed`, branch `embed`)

A separate binary and Cargo workspace. One worker thread owns the CUDA context on one card: it creates it on demand and destroys it after an idle period. The worker serves an OpenAI-compatible hyper front end, and falls back to a CPU path when the card lacks headroom. Kernels: Q8_0 (or opt-in 4-bit) DP4A GEMM on x2 / int8 activation planes, LayerNorm and attention that emit planes, and an f32 reference path. Details and measurements: docs/EMBED.md. *Planned:* hosting the library inside the engine process to share its context.

