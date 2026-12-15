# STATUS — branch `p40` — 2026-12-15: streamed experts run on the P40; Q6 is viable

## State

- **Correct on the P40** (P010, P011): the same bits as the RTX 6000 for Q4 and Q5; both run with their own PLE tables and
  match wm-ref with f32 activations apart from routing ties.
- **Speed, pinned, 18 GiB of experts in VRAM** (P012, median of 3, token-by-token engine, 2K context):
  Q4 36.3, Q5 36.1, **Q6 34.0 t/s** decode. Prompt about 37–41 t/s (no prompt windows on this path yet).
- **Misses are rare** (P003): 0.3–1.2% of expert uses at 18 GiB with a hot list from other prompts, 2–9 MiB per token.
- Q6 decode: GPU busy 76%, 1,078 launches per token, uploads only 1.0 of 28 ms.
- The build detects its CPU (owner): AVX2 on this host, SSE4.2 on the Westmere hosts (AGENTS.md rule 9).
- Page-locked experts are taken in 16 MiB pieces; 256 MiB failed on this host's fragmented RAM (P010).

## Not there yet

2,048 tokens of context, no prompt windows, no graphs, no MTP, no serving on one card. llama-ctl profile `strata-p40-96k`
is defined but not installed (state off).

## Next actions

1. One-card version of the fast engine (PLAN.md, "Not in this foundation", 5): int8 planar dense kernels, graphs, prompt
   chunks, 96K KV, with the streamed experts. Graphs need a plan for misses: the routed ids are read back per layer.
2. Measure the VRAM left for experts at 96K with Q6, with and without MTP, and host RAM with the Q6 PLE table.
3. A hot list from longer, more varied text.

## Open owner decisions

- **Starting quant:** proposal Q6 (P012), instead of Q4 / Q5. No quality amendment needed then.
- **MTP at 96K on 24 GB:** about 1 GB of VRAM that would otherwise hold experts; cheap to give up now that misses are rare.

## Blockers

None.
