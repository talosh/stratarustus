# stratarustus

An inference engine for Qwen4-35B-A3B, written mainly in Rust and built for one machine: a Mac Pro 5,1 with 2x Xeon X5680 (SSE4.2) and 2x Quadro P5000 (sm_61).
It is derived from [Strata](https://github.com/Niko1221/Strata) (MIT, see `THIRD_PARTY_NOTICES.md`).

**Status:** M0 (audit and baselines). See `STATUS.md`.

Start with `AGENTS.md` (rules), then `STATUS.md` (where things stand), then `HANDOVER.md` (how to resume).
The plan is in `ROADMAP.md`; the spec is in `docs/BRIEF.md`.

```
tools/upstream.sh sync && tools/upstream.sh build   # reference engine at the pinned upstream commit
```
