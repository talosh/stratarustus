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

## A window (as built, NM112)

`Nemo::window` runs up to 16 rows (one given token and up to 5 drafts, or up to 15 tokens copied from the text) through captured graphs, one per card and shape: drafter passes, the 40 blocks, output layer.
- **Two chains a block.** The mixer and the feed-forward layer on one stream, the experts beside them on two others (NM59, NM64). Both end at about the same time, so a gain in one alone does not show (NM108). `causal` test: run a kernel twice, what the window gets longer by is what it costs (NM102).
- **The cards meet inside kernels** (`xspin.cuh`): a block's last product sends its sums while it computes (NM106), the same kernel adds the other card's and prepares the next products' inputs. Every place is used an even number of times a window, so the marks start alike.
- **Missing experts:** routings reach the CPU through flags. First halves (W1) missing in VRAM: the CPU does the whole expert. Second halves alone: the cards send the inner values, the CPU reads W2's active columns. The pool's threads take shares; one that lost its core is not waited for (NM112).
- **Recurrence banks** are kept per row, so dropping rejected rows (`State::keep`) copies nothing. A conversation's memory grows 16K tokens at a time out of the experts' slots (NM72); graphs hold until it moves (NM103).
- **Queue depth:** a product with 90 KB of reads an SM in flight makes every other kernel's reads wait 6 us; one block an SM has full bandwidth too (NM105, `WM_NEMO_ALONE=0` to compare).

## Prompts (NM80 to NM96)

Chunks of up to 32,768 rows (`chunk.rs`), in runs of an eighth of the chunk (256 to 1,024 rows). All products on the tensor cores: main matrices 57 ms, experts 142 ms for 1,024 rows of all layers on an RTX 6000. The experts' sums travel run by run beside the feed-forward layer. The missing experts of a layer are split between CPU and PCIe by cost; of those with W1 in VRAM the cards compute the inner values. A chunk behind a conversation is bound by RAM: all missing experts are read once, 21 GB.

## RAM (NM111)

A machine whose modules are not spread evenly over the channels has slow addresses (HARDWARE.md). `examples/ram_check.rs FILE` times the kept file in units of 128 KB and shows how much of it lies there. `WM_NEMO_PLACE=1` has the loader move slow units to faster free memory (`nemo/ram.rs`): 1 to 2 % here, more when much lies badly. It is off by default because it takes nearly all free RAM for half a minute (NM111).

## Settings

| Name | Meaning (default) |
|---|---|
| `WM_NEMO_KEEP=FILE` | the packed experts stay in this RAM file for the next start (off) |
| `WM_NEMO_USES=FILE` | which experts were used, from the last run (off) |
| `WM_NEMO_BITS=12` | main matrices as in the file (8: lossy, owner's decision) |
| `WM_NEMO_THREADS` | the pool's threads (12: one a core) |
| `WM_NEMO_MARGIN_MIB` | card memory left free after loading (448; 320 would do) |
| `WM_NEMO_CHUNK` | longest chunk (32768) |
| `WM_NEMO_CUTS=A,B` | a draft counts from this product of the drafter's shares on, another pass follows from B (0.4,0.9) |
| `WM_COPY=0` | no copied drafts |
| `WM_NEMO_ALONE=0`, `_STEAL=0`, `_PLACE=0`, `_ATTN=0`, `_SELECT=0`, `_LIST=0`, `_PICK=0`, `_GDP=0`, `_SPLIT=0`, `_TWICE=0` | the way before NM105, NM112, NM111, NM78, NM55, NM79, NM93, NM85, NM95, NM91 |
| tests: `WM_NEMO_CARD_MIB`, `WM_NEMO_SLOTS`, `WM_SMS`, `WM_BALLAST` | as if the cards were smaller or slower (`bench/nemochonk/as5000.sh`) |

## Steps

| Step | Done when | State |
|---|---|---|
| N0 baseline | upstream's speed on this machine, interleaved, 24 and 16 GB (NC1-NC5) | Ultra done: 104 / 61.5 t/s with the drafter, 61 / 45 without; Unsloth open (NC4) |
| N1 CPU reference | layers and logits agree with upstream's `--dump-taps`, greedy tokens equal | done at upstream's run-to-run noise (NM1); one check open |
| N2 GPU decode, one token | every block against N1; greedy tokens equal | done (NM7): `wm-engine/src/nemo.rs`, `examples/nemo_run.rs`; one captured graph per card and token |
| N3 prompt chunks | same state and tokens as N2; faster than upstream | works (NM17-NM23, `nemo/chunk.rs`, `nemo/bulk.rs`): 4K at 1,612-1,855 t/s for a new text, 16K at 1,766-1,883; without NVLink 1,313-1,480, 16K at 1,500-1,600 (NM41); cards without tensor cores still read in windows |
| N4 expert tier | 24 and 16 GB; tokens equal to all-resident | works (NM8, NM9): 70 t/s at 24 GB, 59 at 16 GB without a drafter; now 94-97 t/s without a drafter on true 16 GB (NM10-NM14) |
| N5 serve | windows, checkpoints, paged KV, parking, background sessions; the Qwen4 serve tests pass on both models | works (NM43, NM46): windows, checkpoints, sampling, background sessions and parking on slots lent by the experts (428 MiB a card at 32K, 1,689 at 144K, only while a session exists). No paged KV: the caches only grow, on lent slots |
| N6 server | tokenizer = upstream's on a corpus, template = `mistral_common`, tool calls, compaction soak | works (NM47); no pictures |
| N7 drafter, tuning | faster than upstream's best on the same prompts | works: 124-128 t/s with two drafts on true 16 GB (NM10-NM14); upstream on the same file 29-35 (NC4) |

Qwen4 must stay bitwise the same after every step that touches shared code.

## Next for 2x 16 GB without NVLink (2026-12-27)

A window of three rows takes 8.4 ms on RTX 6000s (about 13 as two RTX 5000s; figures up to NM113 say 11.7, NM114). Drafts for requests at temperature 0.95 and above are drawn (NM113; `WM_SPEC_SAMPLE=0`: never, `WM_DRAFT_T`: from a distribution that much sharper, 0.8). Ideas, by expected gain:

| Step | Expected | Quality |
|---|---|---|
| The drafter passes of two conversations in one graph (they run one after the other in a joint window, NM126) | up to 6 % beside a compaction's writing | same |
| The attention's scan halved over both cards deep in a conversation | 1-4 % at 100K | same |
| A drafter trained for several steps, and one without routed experts of its own (NM116) | 3-6 %, up to 15 % together | same: drafts are only proposals |
| Main matrices in 7 or 6 bits | 6-15 % | lossy, KL first; the owner decides |

Not worth it: whole experts over PCIe in replies (280 us against ~130 on the CPU), direct PCIe access between the cards (HARDWARE.md: 2000x slower on this chipset), tighter packing of the experts (NM18), fetching by predicted routing (NM27).

## Compaction rules (state 2026-12-25)

This branch starts at `origin/seamless` b2391e7 and holds UR5K-3 to UR5K-9. **The UR5K-8/9 rules are off unless set**; `bench/p5k/update.sh` sets them on the RTX 5000 machine:
`STRATA_SEAMLESS_PROMPT_FILE=.../seamless_memory_v2.md STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=5`.
The RTX 6000 machine's production has neither the code nor the settings yet. Open upstream of us: `## Tool calls` grows until the memory meets its cap (STATUS.md, 25 Dec 12:11).
