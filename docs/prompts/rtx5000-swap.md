# Task: the two P5000s of this machine are replaced by two Quadro RTX 5000 (Turing, 16 GB)

Same card generation as the RTX 6000 machine (sm_75): the engine and the driver installed here (580, proprietary) support it. Prepared 2026-12-23;
**nothing here has run on an RTX 5000 yet.** A script does the work: `bench/p5k/rtx5000.sh`, in the checkout `/mnt/StorageMedia/dev/stratarustus-seamless`.

## What must not happen

- **The engine in production is built for the P5000 only (sm_61). On an RTX card it computes garbage** and later crashes. Production is off and does not
  start at boot (`sudo llama-ctl use off`, 2026-12-23 14:02). Do not start `rc2-144k` on the new cards before `rtx5000.sh install`.
- On newer cards the engine accepts drafts loosely by default (`WM_SPEC_LENIENT` 0.3, lossy). The owner wants exact replies here: `install` sets 0.

## Before the cards change

1. `llama-ctl status` says `off`; no training job (`trainctl status`).
2. The engine for both kinds of card is there: `target/rtx/release/strata-wm` (99f83a98, built 2026-12-23 from `8275160`, sm_61 + sm_75, no AVX). If not:
   `RUSTFLAGS="-C target-cpu=westmere" CARGO_TARGET_DIR=$PWD/target/rtx WM_CUDA_ARCH=sm_61,sm_75 cargo build --release -p strata-wm`
3. Power, for the owner: NVIDIA rates the RTX 5000 higher than the P5000 (which runs at a 180 W limit here), with other connectors. Check cables and supply
   against the card's data sheet. The NVLink bridge is optional: with it the cards exchange data directly, without it through host memory as now.

## After it, in this order

| Step | What it does | Must say |
|---|---|---|
| `bench/p5k/rtx5000.sh cards` | names, memory, ECC, link; the engine has code for Turing | `NEXT: ... same` |
| `bench/p5k/rtx5000.sh same` | P5000 path on the new cards: 12 replies as saved from the P5000s. Turing path: 3 greedy replies as on the RTX 6000 machine. Speed of both | `12 of 12`, `3 of 3` |
| `bench/p5k/rtx5000.sh full` | memory: a compaction memory beside an 84K conversation, a continued memory, demotion in mid-reply | `PASS`, `PASS`, `oom: False` |
| `bench/p5k/rtx5000.sh install` | the engine and the config into production's folder; the P5000 version stays as `*.p5000` | `NEXT: sudo llama-ctl use rc2-144k` |
| `sudo llama-ctl use rc2-144k`, `bench/p5k/unified.sh verify` | start and check | six `ok` lines |

Every step ends with `NEXT: ...` or `FAILED: ...`. On `FAILED`, stop and report; do not go on. Results: `bench/runs/rtx5000/results.txt`.

**The open question is memory.** The Turing path has only run on 24 GB cards; the 16 GB emulation of T090 covered the P5000 path. If `same` or `full` runs out of
memory, start again with `WM_CC=61` in the config's `env`: the P5000 path, known to fit, at P5000-like behaviour. It can be tried before the swap on the RTX 6000 machine
(production off there): `python3 bench/serve/vram_stub.py --card-mib 15900 &`, then `WM_TIGHT=1 python3 bench/p5k/bgspec_mem_p5k.py <engine> out.json 1` with the
environment of step `full`.

`bench/p5k/sc.sh` and `bench/prec/ps.sh` still build for sm_61 alone: do not use their engines on the new cards.

## Later, each measured on its own

`WM_MTP_DEPTH` 5 (the default on Turing), `WM_SHORT_ROWS` / `WM_TAIL_WIN` (T028: more accurate on the RTX 6000 machine, off here since UP5K-6), the NVLink bridge.

## Back to the P5000s

Production off, cards back, `bench/p5k/rtx5000.sh rollback`, `sudo llama-ctl use rc2-144k`. The new engine also has the P5000 code, so this is only needed if something is wrong with it.
