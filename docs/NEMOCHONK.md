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

## Steps

| Step | Done when | State |
|---|---|---|
| N0 baseline | upstream's speed on this machine, interleaved, 24 and 16 GB (NC1-NC5) | running |
| N1 CPU reference | layers and logits agree with upstream's `--dump-taps`, greedy tokens equal | code written, waits for the GGUF |
| N2 GPU decode, one token | every block against N1; greedy tokens equal | |
| N3 prompt chunks | same state and tokens as N2; faster than upstream | |
| N4 expert tier | 24 and 16 GB; tokens equal to all-resident | |
| N5 serve | windows, checkpoints, paged KV, parking, background sessions; the Qwen4 serve tests pass on both models | |
| N6 server | tokenizer = upstream's on a corpus, template = `mistral_common`, tool calls, compaction soak | |
| N7 drafter, tuning | faster than upstream's best on the same prompts | |

Qwen4 must stay bitwise the same after every step that touches shared code.

## Compaction rules (state 2026-12-25)

This branch starts at `origin/seamless` b2391e7 and holds UR5K-3 to UR5K-9. **The UR5K-8/9 rules are off unless set**; `bench/p5k/update.sh` sets them on the RTX 5000 machine:
`STRATA_SEAMLESS_PROMPT_FILE=.../seamless_memory_v2.md STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=5`.
The RTX 6000 machine's production has neither the code nor the settings yet. Open upstream of us: `## Tool calls` grows until the memory meets its cap (STATUS.md, 25 Dec 12:11).
