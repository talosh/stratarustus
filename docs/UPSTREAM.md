# Upstream Strata: pin, patches, updates

| Item | Where |
|---|---|
| Pin (URL, tag, commit) | `UPSTREAM.lock`, tracked in Git |
| Checkout, with upstream's full Git history | `upstream/strata/`, gitignored |
| Reference builds | `upstream/build/gguf/strata` (GGUF trunk engine), `upstream/build/host/strata-q4-lite` (`.strata` pack host); gitignored |
| Our changes to upstream | `patches/upstream/NNNN-*.patch`, tracked in Git |
| Tool | `tools/upstream.sh sync, build, status, update [ref], diff` |

## Reproducing the reference engine

```
tools/upstream.sh sync    # clone if missing, check out the pin, apply the patches
tools/upstream.sh build   # both engines: ISA floor none (no AVX), sm_61, CUDA 12.9
```

The build flags are in `tools/upstream.sh`. If `ninja` is not on PATH, the script installs it into `upstream/.venv`.

## Baseline names (brief section 8)

- **Unmodified upstream baseline:** the prebuilt upstream release engine. It exits on the X5680 with "does not support AVX2 with FMA and F16C" (EXPERIMENTS.md E001), so it can't be measured on this machine.
- **Compatibility-patched baseline:** upstream source at the pin, built with `-DSTRATA_ISA_FLOOR=none` (an upstream option) and the flags in `tools/upstream.sh`.
  - The GGUF engine needs no source patch.
  - The `.strata` host needs patch 0001.
  - Every baseline in BENCHMARKS.md is this one unless the row says otherwise.

## Patch rules

- One concern per patch, with a header saying what it does, why, and what turning it off restores.
- The default must match upstream behaviour wherever possible: put the change behind an option.
- Number patches in apply order. To edit one:
  1. `sync`;
  2. change files in `upstream/strata`;
  3. `git -C upstream/strata diff > patches/upstream/NNNN-name.patch`, then put the header back on;
  4. `git -C upstream/strata checkout .`, then `sync` again, to prove the patch applies cleanly.

## Following upstream

1. Run `tools/upstream.sh update [tag]`. It lists commits and a diffstat for the paths we track (q4lite, quant, kernels, spec, the build, Qwen4 and older-GPU docs) and checks whether each patch still applies. It does not move the pin.
2. To move the pin, set `commit=`/`tag=` in `UPSTREAM.lock`, then run `sync` and `build`.
3. Re-run the CORRECTNESS.md oracle checks and the baseline suite.
4. Commit the lock file, any patch updates, and the new baseline rows together. Note what changed in EXPERIMENTS.md if the baseline moved.

## Deviation from the brief

The brief (sections 4 and 5) asks for a fork that keeps upstream history, with unused parts removed. The owner chose a gitignored checkout instead (BRIEF amendment A2):
- upstream history stays available in `upstream/strata`;
- the unused parts of upstream (UI, installer, HIP/SYCL, other models) are simply never built or ported, not deleted.
