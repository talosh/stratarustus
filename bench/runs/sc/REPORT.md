# P5000: seamless branch results

```
2026-12-16 04:39:43 UTC
commit: 2c7b30bced9d3573318085c9c9bedfabcbaac151
engine: 6edb92abc76a988b  reference: 0b8ceba
index, name, clocks.current.sm [MHz], clocks.current.memory [MHz], power.limit [W], temperature.gpu, memory.free [MiB], pcie.link.gen.current, pcie.link.width.current
0, Quadro P5000, 139 MHz, 405 MHz, 180.00 W, 33, 16264 MiB, 1, 16
1, Quadro P5000, 139 MHz, 405 MHz, 180.00 W, 38, 16264 MiB, 1, 16
```

## Check
```
CHECK: FAIL
.ff 256 t 1 grid 0: three launches 63.9 us, fused 67.0 us (+4.9%)
ff 256 t 2 grid 0: three launches 83.9 us, fused 91.3 us (+8.9%)
ff 256 t 4 grid 0: three launches 131.9 us, fused 149.2 us (+13.1%)
ff 256 t 6 grid 0: three launches 187.4 us, fused 207.8 us (+10.9%)
greedy/short96           same (48 tokens)
greedy/mix1500           same (64 tokens)
greedy/mix4200           same (64 tokens)
greedy/resume            same (64 tokens)
greedy/short96_again     same (48 tokens)
sampled/short96          same (48 tokens)
sampled/mix1500          same (64 tokens)
sampled/mix4200          same (64 tokens)
sampled/resume           same (64 tokens)
sampled/short96_again    same (48 tokens)
PASS: identical
parity {'same_ids': False, 'same_as_cold': True, 'cold_vs_ref_first_diff': 55, 'n': 64, 'resume': 0, 'expect_resume': 3999, 'ref_ttft_s': 0.31094547105021775, 'adopt_ttft_s': 3.924355595954694, 'ref_tps': 90.13532442333712, 'adopt_tps': 89.61528209832923, 'job_ms': 'JERR p1 memory: 1359 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'job_tokens': 4000, 'jack': 'JERR p1 memory: 1359 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)'}
bggen {'same_ids': False, 'n': 0, 'first_diff': None}
isolate {'error': 'JERR i1 memory: 1357 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'same_ids': None, 'stat': 'JS mode=RECOVERY fg=1507 pool=- jobs=0 share=0.25 chunk=128 free=1357,1349 slices=0 adopted=0 failed=3'}
catchup {'first': 'JERR c1 memory: 1357 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'second': 'JERR c2 memory: 1357 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'reused': 1357, 'resume': 0, 'expect_resume': 4299, 'second_ms': 'JERR c2 memory: 1357 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)'}
stop {'done': 'JERR s1 memory: 1357 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'fg_after_ok': True, 'stat': 'JS mode=RECOVERY fg=1615 pool=- jobs=0 share=0.25 chunk=128 free=1325,1317 slices=0 adopted=0 failed=6'}
fault create: {'job': 'JERR f1 fault injection: create', 'same_ids': True, 'resume': 0, 'stat': 'JS mode=RECOVERY fg=4247 pool=- jobs=0 share=0.25 chunk=128 free=1287,1279 slices=0 adopted=0 failed=1'}
fault slice: {'job': 'JERR f1 memory: 1359 MiB free on a card, a background session needs 1536 MiB (WM_BG_MIN_FREE_MB)', 'same_ids': True, 'resume': 0, 'stat': 'JS mode=RECOVERY fg=4247 pool=- jobs=0 share=0.25 chunk=128 free=1287,1279 slices=0 adopted=0 failed=1'}
```
