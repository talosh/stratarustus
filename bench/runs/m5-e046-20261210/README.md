# E046: baseline package (A/A)

E044 configuration (`WM_Q8_PLANES=1 WM_GRAPH=1`, `generate --gpus 0,1 --tp`), two identical arms, 4 ABBA pairs.
Produced by `python3 bench/m5/ab.py <model dir> bench/runs/m5-e046-20261210 --arm base --arm base2 --pairs 4`
at commit d00f0d8 plus the harness (`--timings-out`, settings line). Files: `config.json`, `results.jsonl`,
`summary.json`; `raw/` (stderr, ids, per-token timings) is not committed.
