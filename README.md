# stratarustus

An inference engine for Qwen4-35B-A3B, written mainly in Rust and built for one machine: a Mac Pro 5,1 with 2x Xeon X5680 (SSE4.2) and 2x Quadro P5000 (sm_61).
It is derived from [Strata](https://github.com/Niko1221/Strata) (MIT, see `THIRD_PARTY_NOTICES.md`).

**Status:** in production on that machine since 2026-12-13: release `q6-rc2` (Qwen4-35B-A3B UD-Q6_K_XL on both P5000s, exact MTP decode, 96K / 112K / 128K context choices) with the llama-chat embedding service on :8095. See `STATUS.md` and `docs/Q6_DEPLOYMENT.md`.

Start with `AGENTS.md` (rules), then `STATUS.md` (where things stand), then `HANDOVER.md` (how to resume).
The plan is in `ROADMAP.md`; the spec is in `docs/BRIEF.md`. The model math is in `docs/QWEN4_MATH.md`, model files in `docs/MODELS.md`, the reference engine in `docs/UPSTREAM_AUDIT.md`, the next milestone in `docs/M3_PLAN.md`.
- [docs/M3_IMPROVEMENTS.md](docs/M3_IMPROVEMENTS.md): consolidated log of the decode improvements, open items and a review checklist
- [docs/M3_KERNELS.md](docs/M3_KERNELS.md): kernel inventory, tests, per-kernel profile, ideas for the next pass

Build: `cargo build --release` (needs CUDA 12.9 at `/usr/local/cuda-12.9` or `CUDA_HOME`); GPU tests: `WM_GPU_TESTS=1 cargo test --release -p wm-cuda`.

```
tools/upstream.sh sync && tools/upstream.sh build   # reference engine at the pinned upstream commit
```
