# HANDOVER — branch `p40` (single Tesla P40, 96K context)

Read AGENTS.md, then this file, then [STATUS.md](STATUS.md) (this folder). Design and order of work: [PLAN.md](PLAN.md). Ledger: [EXPERIMENTS.md](EXPERIMENTS.md); machine facts: [HARDWARE.md](HARDWARE.md).

## Goal (owner, 2026-12-14)

- The fastest correct Qwen4-35B-A3B engine on **one Tesla P40 (24 GB) with 96K context**, served as one llama-ctl
  profile on the P40 host. Branch `p40`, separate from production on the 2x P5000 host (main, q6-rc2).
- Starting quant: the owner expected Q5 or Q4, because Q6 does not fit 24 GB. With experts streamed from RAM, **Q6 decodes
  within 7% of Q4** (P012), so Q6 is the proposed start; the owner decides. A Q4 / Q5 default would still need an owner
  amendment in docs/BRIEF.md (AGENTS.md rule 1).

## Environment on the P40 host

Host paths, the SSH user for the P5000 host, and host-specific installation notes are in `local/HOST_PATHS.md`
(gitignored). Placeholders below: `$P40_DATA` (model data), `$P40_INSTALL` (planned production install).

- **GPU index.** With `CUDA_DEVICE_ORDER=PCI_BUS_ID` the P40 is device 0; the second card (M6000) is not used.
  Scripts find the P40 by name.
- **Test pin (every P40 test).** `bench/p40/pin_check.sh --apply` (sudo) sets application clocks 3615/1366 MHz and
  persistence mode; without `--apply` it only checks and fails if the pin is missing. The pin is lost on reboot and on
  any driver reload/reinstall: P001 ran at 1303 MHz because of that. Record clocks, temperature and throttle reasons
  during every timed run (`bench/p40/smoke.sh` shows how). **Production is not pinned:** reset with
  `sudo nvidia-smi -i 0 -rac` before handing the card to the service.
- **Build.**
  ```sh
  export CARGO_HOME=$HOME/.cargo CUDA_HOME=/usr/local/cuda-12.9 WM_CUDA_ARCH=sm_61
  cargo build --release --offline --target-dir target/p40
  ```
  The build detects the CPU, so here it uses AVX2 / FMA; the binary does not run on the Westmere hosts. The AVX audit
  (`tools/check_isa.sh`) applies to Westmere binaries only (AGENTS.md rule 9).
- **Run.** `export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID`. Without it, `libcudart`
  resolves to an older CUDA 12.4 copy on this host's default library path.
- **Cargo.** The system Rust install is root-owned and the user's global git config names an HTTP proxy that is
  usually down. Use `CARGO_HOME=$HOME/.cargo` (crates already fetched) and `--offline`; to fetch new crates add
  `--config 'http.proxy=""'`. Do not edit the user's git config.

## Models on the P40 host (`$P40_DATA`, copied from the P5000 host, read-only there)

| Path | Size | Notes |
|---|---|---|
| `models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf` | 29.5 GB | as production |
| `models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` | 21.8 GB | PLE shard (Q6/Q8) |
| `models/qwen4-35b-a3b/trunk40-UD-Q5_K_XL.gguf` + `…UD-Q5_K_XL-00002-of-00002.gguf` | 27.1 + 15.4 GB | Q5 trunk + its shard 2 |
| `models/qwen4-35b-a3b/trunk40.gguf` + `…UD-Q4_K_XL-00002-of-00002.gguf` | 24.1 + 11.5 GB | Q4 trunk (upstream name `trunk40.gguf`) + its shard 2 |
| `models/qwen4-35b-a3b/mtp-rt/`, `expert-profile-40x256.bin` | 0.9 GB | MTP runtime; upstream expert profile (binary `STRP` v1 layout, not a frequency table) |
| `packs/qwen4-35b-a3b-ud-q{4,5,6}_k_xl/` | 0.6–0.8 GB each | tokenizer + pack metadata |

PLE table types (GGUF headers, 2026-12-14): IQ4_NL in the Q4 shard, Q5_1 in the Q5 shard, Q8_0 in Q6. All three decode on the host.

## What exists for one card today

- The fast engine (H2 / `--tp`, windows, MTP, serve) is **two-card only**. The single-card path is the v0 reference
  `ref-forward --gpu <dev>` (experts streamed from host per token). P001: it runs Q6 on the P40 (2.4 GiB resident,
  0.66–4 s per position; timings unverified).
- The TP loader expects **Q6_K** routed experts (and Q8_0 from the RTX 6000 work).
- The one-card engine also streams Q4_K / Q5_K / Q6_K experts from RAM (next section). It is still the token-by-token
  engine: 2,048 tokens of context, no windows, MTP or graphs.

## Streamed experts

The engine wants a 40-layer trunk view, made once from shard 1 (byte-exact slices, no requantising; shard 2 is used as is):
`python <upstream>/terminal/tools/qwen4_split_gguf.py --gguf <Q4 shard 1> --out trunk40.gguf`. On the P40 the Q4
and Q5 trunks give the RTX 6000's bits (P010) and run with their own PLE shards (P011).
`tools/gguf_inventory.py` takes the output file first: `gguf_inventory.py out.json model.gguf`.

```sh
# what fits where, without a GPU; --trace replays a routing.txt and prints hits and MiB per token
strata-wm expert-plan --expert-vram 19 --expert-ram 6 trunk40.gguf
# the run; generate takes the same flags with --gpus <dev>
strata-wm ref-forward out --tokens-file t.ids --gpu 0 --expert-vram 19 --expert-ram 6 trunk40.gguf <Q4 PLE shard>
# a profile of hot experts from that run's routing, then fixed in VRAM
strata-wm expert-plan --trace out/routing.txt --write-profile hot.txt
strata-wm ref-forward out2 ... --expert-profile hot.txt --expert-fixed 0.8 ...
```

- `--expert-vram` (GiB) turns streaming on. It covers the expert slots only: leave room for ~2.5 GiB of dense weights and
  state. Too much fails at load with the size it asked for.
- `--expert-ram` (GiB) is **page-locked**: the kernel cannot reclaim it. With 31 GiB in this host keep it well below what
  the PLE table's page cache needs. Cold experts past it are read through the file mapping, which works but costs a
  host copy, and a disk read when the page is not cached.
- Code: `crates/wm-engine/src/tier.rs` (who lives where, no GPU), `stream.rs` (memory and copies),
  `crates/wm-cuda/kernels/moe_qk.cu` + `qk.cuh` (kernels), `crates/wm-cpu/src/q45_k.rs` (reference and layout).
- Checks: `WM_GPU_TESTS=1 WM_GPU=<dev> cargo test --release -p wm-cuda --test moe_qk` and `... -p wm-engine`. They need no
  model and under 200 MiB of VRAM.
- Comparing logits with a reference: set `WM_ACT=f32` on the engine, use real text, and look at `routing.txt` first. A
  tie between the 8th and 9th expert can fall either way and moves KL from 1e-8 to 1e-3 (P007).

**Timed runs:** `bench/p40/run.sh <run dir> <name> <strata-wm args>` (pin check, telemetry, exit 3 on throttling). Always
pass a profile and enough `--expert-ram` for every cold expert: with an empty pool or experts left in the file mapping the
run times the disk (P002). Q6 at 18 GiB: `--expert-vram 18 --expert-ram 10.5 --expert-profile
bench/runs/p40-p003-routing-20261215/heldout-q6-l4-json.txt`.

## VRAM budget (estimate, 2026-12-14)

From `strata-wm inspect-model` on each trunk. Overheads other than KV are guesses until measured.

| | Q4 (UD-Q4_K_XL) | Q5 (UD-Q5_K_XL) | Q6 (UD-Q6_K_XL) |
|---|---|---|---|
| Routed experts | 21.39 GB: Q4_K ×48, Q5_K ×48, Q6_K ×24 tensors | 24.14 GB: Q5_K ×64, Q6_K ×56 | 26.42 GB: Q6_K ×120 |
| Rest of trunk (attention, GDN, HC, head, embd, router, shared) | 2.73 GB (head Q6_K, token_embd IQ4_NL) | 2.98 GB | 3.10 GB |
| Over a ~19–20 GB expert budget | ~1.5–2 GB | ~4–5 GB | ~6.5–7 GB |
| New expert kernels | Q4_K + Q5_K | Q5_K | none |
| PLE shard (host RAM, 31 GiB host) | 11.5 GB | 15.4 GB | 21.8 GB |

Budget: 25.77 GB card − non-expert weights − CUDA context (~0.3 GB) − KV at 96K (~1.6 GB: about 250 MiB per 16K
tokens over both P5000s, docs/Q6_DEPLOYMENT.md) − MTP drafter (~1 GB) − workspace (~1 GB). **Even Q4 does not fit
fully resident with MTP at 96K**, so every option needs a cold-expert tier in host RAM (or Q4 without MTP at first).
The real cost is the routed *mass* that misses the card, not the bytes: measure it.

## Next steps (proposed, in order)

1. Done: correctness on the P40 (P010, P011), routing mass (P003), floor timings (P002, P012).
2. **Longer and more varied prompts** for the hot list (P003 used 3,190 tokens of English code / prose / JSON), once the
   engine reads past 2,048 tokens.
3. **Design the single-card engine:** one-card H2 placement (all layers on one device, no exchanges), resident hot
   experts + host cold tier (CPU SSE4.2 compute vs PCIe fetch of misses; PCIe 3.0 x16 here, not 2.0), KV for 96K,
   PLE in host RAM (watch the 31 GiB limit with the Q6 shard).
4. **Q4_K / Q5_K experts:** f32-activation kernels done (P005). Open: DP4A versions, then the owner's precision tuning.
5. **Production:** llama-ctl profile `strata-p40-96k` (unit `strata-p40-96k.service`, config
   `$P40_INSTALL/serve/strata-p40-96k.json`, binary `$P40_INSTALL/bin/strata-wm`); add the console model-map line;
   the unit resets clocks (`nvidia-smi -rac`) at start.

## llama-ctl on the P40 host

- Cut to the single profile `strata-p40-96k` on 2026-12-14 (owner). The unit and install do not exist yet; state is
  `off`. The old profiles, their units and configs are archived (path in `local/HOST_PATHS.md`).
- `llama-guard` and `llama-revive` now do nothing for an unknown state (they used to start the old default).
- The console model map is empty; the user's console settings still list the old models (not edited).

## Gotchas

- Driver installs on this host must use the vendor-kit flags in `local/HOST_PATHS.md`; a plain `.run` install breaks
  a GL-dependent service. Stop that service and set persistence off before unloading the modules.
- `/boot` is small (507 MB): kdump is off and the NVIDIA modules are omitted from the initramfs
  (`/etc/dracut.conf.d/zz-omit-nvidia.conf`). An initramfs rebuild now fits.
- The host has 31 GiB RAM: the Q6 PLE shard alone is 21.8 GB. Watch page-cache pressure in every timed run.
