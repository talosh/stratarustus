# NemoChonk in our engine (plan and state, 2026-12-25)

Goal (owner, 2026-12-25): run Mistral 5 NemoChonk Nano 95B-A7B in **our** Rust engine with everything the Qwen4 path has: both cards at work on every token,
verify windows with a drafter, paged KV, checkpoints, parking, background compaction (the UR5K-9 rules), `strata-api`. Upstream's engine is the reference and the baseline, not the product.

## The model, as the engine sees it

40 blocks over three residual streams of 3072 (f32). Vocabulary 262,144. Source of the mathematics: upstream `engine/src/nemochonk` at 64056e7d7; ours: `crates/wm-ref/src/nemo.rs`.

| Part | Count | What it is | State |
|---|---|---|---|
| GDP mixer | 32 | gated linear recurrence: 24 heads, 3 Householder-like updates a token, 4-tap convolution before it | 24 x 64 x 128 f32 (768 KiB) + 3 x 16,896 values per block |
| DSA mixer | 8 | 16 query heads on **one** key / value head of 256, no positions; past 2048 tokens the best 2048 by a small indexer | 640 values a token per block |
| MoE | 28 | 512 experts, 10 a token, 768 -> 4096 -> 768 (MXFP4), plus a shared expert | |
| dense FFN / none | 4 / 8 | | |

Router and experts read the streams **before** the block's mixer: they can run beside it, and a missing expert has the mixer's time to arrive.

## Sizes (from the UD-Q8_K_XL headers; `budget` = 147,456 tokens, 0.9 GiB scratch per card, an estimate)

Experts 44.62 GiB; trunk on the cards 7.81 GiB as BF16 (the file's own type), 4.15 GiB as Q8_0 (lossy: opt-in, own test). KV 10 KiB a token as BF16 = 1.41 GiB. Conversation state apart from KV: ~25 MiB.
Experts that fit: 24 GB cards 81% (BF16 trunk) / 89% (Q8_0); 16 GB cards 45% / 53%. The rest needs a RAM tier.

## Design

1. **Third variant of `AnyEngine` / `AnyState`** (`wm-engine/src/nemo/`), chosen by `general.architecture`. The Qwen4 path is not touched; `serve.rs` / `serve_bg.rs` stay common,
   with EOS, vocabulary, turn marker and thought markers taken from the engine instead of constants.
2. **Both cards on every token (H2).** Heads and rows are split as for Qwen4; every expert is split along its 4096 inner rows, half per card, so the load is even whatever the router picks.
   Exchange: 3072 values after the mixer / shared expert, 768 after the experts (NVLink where present, else host memory).
3. **Expert tier.** A slot pool per card (both halves in the same slot number). Misses: computed on the CPU by `chonk-cpu` or copied; which one is measured, not assumed. Promotion by use.
4. **State.** GDP state and convolution banks as the GDN ones (per-row banks for verify windows); KV and indexer keys through the existing paged KV. Checkpoints are ~25 MiB, so several are cheap.
5. **Server.** Tekken tokenizer, Mistral template (`[INST]`, `[THINK]`, `[TOOL_CALLS]`), its tool-call parser. Compaction, memories and pacing are model-independent and stay as they are.
6. **Drafter.** After plain decoding is exact and fast: the GGUF's MTP block, then upstream's DMTP5 if it is better.

## Expert tier for 16 GB cards (N4; measured 2026-12-25, NM2-NM5)

The machine reads 22-25 GB/s from RAM whoever asks, CPU or PCIe, so a miss costs its bytes. In order of gain:

1. **Placement that follows the text.** Which experts a reply needs moves fast: 34 % were used by the layer's previous token, 72 % within its last 16. Heat = decayed uses (half-life 64-256 tokens, the prompt's routing counts too); a miss is copied into VRAM when its expected uses save more bytes than the copy costs. Simulated (`tier_sim.cpp`, 7,882 slots, W2 by rows): 94 % of a reply's experts in VRAM; upstream has 80-86 % on the same trace.
2. **W2 by column** (`chonk-cpu/src/cols.rs`): 16 % of the inner values are non-zero on real inputs (p90 28 %), the CPU reads only those columns. Exact zeros, no quality loss.
3. **Halves as cache units**: W1 in VRAM, W2's active columns on the CPU. Another -0.4 ms a token in the simulation, but one more round trip per layer. After 1 and 2, only if it still pays.
4. Cold experts go into 2 MiB pages of the fast kind (25 GB/s; the evenly interleaved ones read 16 GB/s, NM3): classed by latency at load.

Simulated RAM traffic a reply token: whole experts, rows 56 MB; columns 48 MB; halves 39 MB. The simulation ignores latency, so these are lower bounds.

## A window (as built)

`Nemo::window` runs up to 4 rows (given tokens, then drafts) through one captured graph per card: drafter passes, the 40 blocks, head, argmax. The cards meet inside kernels (`xspin.cuh`); routings reach the CPU through flags,
its sums for missing experts come back the same way. Recurrence banks are kept per row, so dropping rejected rows (`State::keep`) copies nothing. Trunk matrices have 12 bits a weight; experts lie in a slot as in RAM (W1 by rows, W2 by columns).
On 16 GB a window of three rows takes ~16 ms: ~6.2 waiting for routings, 6-9 on the CPU for 47-72 missing experts, 1.7 after the last, 0.6 launch.

## Steps

| Step | Done when | State |
|---|---|---|
| N0 baseline | upstream's speed on this machine, interleaved, 24 and 16 GB (NC1-NC5) | Ultra done: 104 / 61.5 t/s with the drafter, 61 / 45 without; Unsloth open (NC4) |
| N1 CPU reference | layers and logits agree with upstream's `--dump-taps`, greedy tokens equal | done at upstream's run-to-run noise (NM1); one check open |
| N2 GPU decode, one token | every block against N1; greedy tokens equal | done (NM7): `wm-engine/src/nemo.rs`, `examples/nemo_run.rs`; one captured graph per card and token |
| N3 prompt chunks | same state and tokens as N2; faster than upstream | works (NM17-NM23, `nemo/chunk.rs`, `nemo/bulk.rs`): 4K at 1,612-1,855 t/s for a new text, 16K at 1,766-1,883; without NVLink ~900 t/s so far (NM35); cards without tensor cores still read in windows |
| N4 expert tier | 24 and 16 GB; tokens equal to all-resident | works (NM8, NM9): 70 t/s at 24 GB, 59 at 16 GB without a drafter; now 94-97 t/s without a drafter on true 16 GB (NM10-NM14) |
| N5 serve | windows, checkpoints, paged KV, parking, background sessions; the Qwen4 serve tests pass on both models | |
| N6 server | tokenizer = upstream's on a corpus, template = `mistral_common`, tool calls, compaction soak | |
| N7 drafter, tuning | faster than upstream's best on the same prompts | works: 124-128 t/s with two drafts on true 16 GB (NM10-NM14); upstream on the same file 29-35 (NC4) |

Qwen4 must stay bitwise the same after every step that touches shared code.

## Next steps for 2x 16 GB without NVLink (2026-12-25)

Now: replies 113 t/s in ~18 ms steps (NM24); prompts in windows of 4 tokens, 100-180 t/s. Measured on RTX 6000s with `WM_NVLINK=0`; two RTX 5000s have two thirds of their units and memory speed. Gains are estimates.

| # | Step | Expected | Quality |
|---|---|---|---|
| 1 | Chunked prompt reading through page-locked RAM. Exchange the last matrix's BF16 inputs instead of f32 partial sums (~324 KB a token instead of 1.1 MB); each card then computes both halves and adds them as now, so the result should be bitwise that of the NVLink path. The other card's halves (~565 MB) stay in RAM and are unpacked once a chunk; data comes in through a pulling kernel, never DMA behind expert copies | prompts 7-10x | same |
| 2 | Output layer in two steps: a 2-bit copy (~100 MB a card) picks candidates, their exact rows are computed; the exact rows can live in RAM (~300 more expert slots). Also lets the drafter choose from the whole vocabulary | -1.5 ms, +4 % drafts taken | exact pick with a measured margin; the tail's probabilities when sampling with plain top-p are approximate |
| 3 | Launch the next step while the current one ends (its first kernel waits for a flag); merge small kernels (router + latent-down, reads into products); send partial sums as they are computed | -1.5 ms | same |
| 4 | W1 of less-used experts in VRAM, W2 on the CPU (NM26) | -1 ms | same |
| 5 | Drafts copied from the text itself when it repeats | up to ~1.7x on code, JSON and quotes, nothing on prose | same |
| 6 | 8-bit trunk, int8 with a scale per 32, tensor-core kernel | **built, the default** (owner, 2026-12-25), +12 % (NM29, NM32) | lossy: KL 2.0e-3, noise 1.1e-3; `WM_NEMO_BITS=12` for the file's weights |

Not worth it: whole experts over PCIe in replies (280 us against ~130 on the CPU), direct PCIe access between the cards (HARDWARE.md: 2000x slower on this chipset), tighter packing of the experts (NM18), fetching by predicted routing (NM27).

## Compaction rules (state 2026-12-25)

This branch starts at `origin/seamless` b2391e7 and holds UR5K-3 to UR5K-9. **The UR5K-8/9 rules are off unless set**; `bench/p5k/update.sh` sets them on the RTX 5000 machine:
`STRATA_SEAMLESS_PROMPT_FILE=.../seamless_memory_v2.md STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=5`.
The RTX 6000 machine's production has neither the code nor the settings yet. Open upstream of us: `## Tool calls` grows until the memory meets its cap (STATUS.md, 25 Dec 12:11).
