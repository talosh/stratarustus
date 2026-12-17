# PP-19: is the thinking loop the model's own? (2026-12-15)

The owner saw the model's thinking stuck in a loop after several context compactions: 72 short sentences ("Let me
produce. / Done. / Let me write the file. / Now. / Producing. / ..."), ending in "I'm clearly stuck in a loop. Let me
produce the output." This replays that loop as fixed thinking text and asks, at each sentence end, how likely the model is
to end its thinking (`</think>`) under production's thinking sampler (T 1.0, top-k 20, top-p 0.95, cut in the engine's
order).

- **Context:** a coding agent's turn after a compaction (system prompt, three tools, the summary, one plan paragraph
  ending "Let me write the file."), built with production's pack template and tokenizer (`bench/loop/make_fixtures.py`).
  The context is synthetic: the real one, after several compactions, is not available.
- **Model:** stock Qwen4-35B-A3B UD-Q6_K_XL. Production on this box serves the huihui (abliterated) Q6; not replayed.
- **Arithmetic:** the CPU reference wm-ref (f32 / f64), plus two one-card GPU controls. Commands, checksums and times are in
  `config.txt`; the tables in `model.txt` and `controls.txt`.

## Result: exact arithmetic

| Where (fixture `loop-s`) | `</think>` live (raw) |
|---|---|
| After the plan's "Let me write the file." | 78.2% (73.7%) |
| Loop sentences 0–2 ("Let me produce." / "Done." / "Let me write the file.") | 75%, 76%, 59% |
| Loop sentences 3–4 | 27%, 25% |
| Loop sentences 5–9 | 0–8% |
| Loop sentences 10–69 | **0.00%** (raw 0.02–3.6%: below top-p 0.95's cut) |
| Sentence 70 "Let me just write it." / 71 "I'm clearly stuck in a loop. ..." | 77.4% / 36.0% |

- `exit-s` (the model ends its thinking right after the plan): 78.2% at that point. `loopexit-s` (it ends after 36 loop
  sentences, "Producing the call."): live 0.00%, raw 0.98%.
- `</think>` after a blank line is 0.00% everywhere: the template writes it right after the text.
- Chance of never leaving, from the plan's end on: **0.243% by loop sentence 10**, 0.035% through all 72.

**PP-19 as written is rejected.** Its threshold was a median below 5% per sentence end and below 50% chance of leaving
anywhere. The median is 0.00%, but the chance of leaving anywhere is 99.8%: in this context the model nearly always
leaves at the start. What exact arithmetic does show is that **the loop is absorbing.** From about ten repeats on, `</think>`
falls below the top-p cut, so sampling can no longer end the thinking. Only a sentence that breaks the pattern (70: "Let
me just write it.") reopens the exit. Getting caught takes luck in the first ten sentences (0.24% here). How much luck the
real context needs is not known: after several compactions it may well be more.

## Controls: one GPU card (single-card engine path, not production's two-card path)

| Setting, `loop-s` against wm-ref | KL mean | top-1 | exit log-odds, 95% CI | copy | never leaving by sentence 10 / to the end |
|---|---|---|---|---|---|
| f32 activations, KV, QSA keys (`exact1`) | 1.9e-12 | 100% | +0.000 | +0.000 | 0.243% / 0.035% (same) |
| default int8 (`int81`) | 1.6e-2 | 97.4% | **−0.135 (−0.217..−0.055): UNCLEAR** | −0.007 | **0.353% / 0.047%** |

- The GPU exact setting reproduces wm-ref, so it is a valid reference for PP-20, the whole-engine test.
- On one card, int8 shifts the early exits both ways. Loop sentences 0–4, where leaving is likely (25–75%), lose 0.15–0.30
  in log-odds. Sentences 5–9, where it is not (5–9%), gain 0.19–0.32. Net effect: the chance of getting caught rises from
  0.243% to 0.353%. That is one replay with correlated rows, on a path production does not use. It is a reason to run
  PP-20, not a finding about production.

## What this means for the owner's question (interpretation)

- A deep loop is the model's and the sampler's doing: exact arithmetic is stuck the same way once inside. Precision can
  only change the way in, the first ~10 sentences. PP-20 measures that on the two-card engine: on the P5000 as step 5
  of docs/prompts/p5000-speed.md, and on this box in an owner window.
- Untested possibilities: a sampler change for thinking (production's thinking defaults have no presence penalty), and
  a server-side loop detector. Neither is part of PP-19 or PP-20.
