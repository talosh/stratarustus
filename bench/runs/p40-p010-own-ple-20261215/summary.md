# P010: each model with its own PLE table (2026-12-15)

**Correctness only, no timing:** an RTX 6000 (not a P40), production loaded on the same card.

- **Build:** branch `p40`, `WM_CUDA_ARCH=sm_61` only, engine code of 5294715 (unchanged since).
- **Models:** the Q4 and Q5 trunk views of P008 / P009, now each with its **own** shard 2 (sha256 checked by `fetch.sh`):
  the PLE table `per_layer_token_embd.weight` is IQ4_NL in Q4 (11.52 GB), Q5_1 in Q5 (15.36 GB). The CPU reference reads
  the same file.
- **Input:** P008's 48 tokens (`tokens.ids`), token by token. Runs s1 (`--expert-vram 0.5`), s2 (`--expert-vram 1.5
  --expert-ram 6`), f32 (as s2, `WM_ACT=f32`), ref (wm-ref, CPU).

## Result

1. **s1 and s2 are bit-identical** in both models: logits, taps, routing (`md5.txt`).
2. **Q5 (Q5_1 table), f32 against wm-ref:** top-1 48/48, KL mean 3.8e-6, max 9.2e-5; 3 of 1,920 expert sets differ, from
   one near-tie at position 44 (layer 33: both experts print 0.0770).
3. **Q4 (IQ4_NL table), f32 against wm-ref:** top-1 48/48, KL mean 1.1e-3, max 1.4e-2; 83 of 1,920 expert sets differ.
   They start at one near-tie at position 13 (layer 38: experts 180 and 107 both print 0.0867), which f32 sums and
   wm-ref's f64 sums decide differently; every later position then carries the change. P008 had the same kind of tie
   at position 41 (7 sets differ), so its mean KL was lower. Not a decode fault: the engine takes its PLE rows from
   wm-ref's own lookup (`wm_ref::ple_embedding`, `row_f32`), the same function the reference uses.
4. Default int8 activations: KL mean 0.032 (Q4) and 0.030 (Q5) against wm-ref, as with the Q6 table (P008 0.030, P009
   0.042): the gap is int8's.
5. **What the table's own quantisation changes** (f32 run with the own table against the f32 run with the Q6 shard's
   Q8_0 table): KL mean 0.024 (Q4, IQ4_NL), 0.031 (Q5, Q5_1); top-1 46/48 and 45/48. That is what these published
   files are; nothing for the engine to correct.
6. Card 0 kept at least 2.9 GB free; production answered throughout (`/health` 200).
