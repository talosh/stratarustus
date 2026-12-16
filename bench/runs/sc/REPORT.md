# P5000: seamless branch results

```
2026-12-16 04:56:12 UTC
SC_ENV: WM_BG_MIN_FREE_MB=492 WM_BG_MTP=1
commit: 177cf01d16ebcd20656c43c3cd57be04e7f9c122
engine: 783550cd708bbca3  reference: 0b8ceba
index, name, clocks.current.sm [MHz], clocks.current.memory [MHz], power.limit [W], temperature.gpu, memory.free [MiB], pcie.link.gen.current, pcie.link.width.current
0, Quadro P5000, 696 MHz, 810 MHz, 180.00 W, 47, 16264 MiB, 2, 16
1, Quadro P5000, 708 MHz, 810 MHz, 180.00 W, 55, 16264 MiB, 2, 16
```

## Background session memory
```
mtp: free before 1459 MiB, a session took 300 MiB per card, adopted correctly: True
nomtp: no result
USE: SC_ENV="WM_BG_MIN_FREE_MB=492 WM_BG_MTP=1"
[mem] with background session 1: free MiB 1084 / 1052
[mem] == with background session 1 ==
[mem] category          gpu0      gpu1    pinned
[mem] other              0.0       0.0      23.7
[mem] w.dense          652.0     652.0       0.0
[mem] w.experts      12600.0   12600.0       0.0
[mem] w.shared          63.8      63.8       0.0
[mem] w.router          80.6      80.6       0.0
[mem] w.qsa             25.0      25.0       0.0
[mem] w.ple             40.2      40.2       0.0
[mem] w.head           257.7     257.7       0.0
[mem] w.hc             349.4     349.4       0.0
[mem] mtp.weights      370.5     352.4       0.0
[mem] kv.main          220.3     210.0     320.0
[mem] kv.stage           0.0       0.0       0.0
[mem] kv.pool          183.6     183.6       0.0
[mem] qsa.comp          20.0      20.0       0.0
[mem] qsa.raw           10.0      10.0       0.0
[mem] qsa.scratch        6.8       2.4       0.0
[mem] gdn.state         63.8      63.8       0.0
[mem] gdn.bank          62.8      62.8       0.0
[mem] ple.state          1.1       1.1       0.0
[mem] scr.decode         1.3       1.3       0.0
[mem] scr.window         5.1       5.1       0.0
[mem] scr.prefill        0.0       0.0       0.0
[mem] xchg               0.1       0.1       0.3
[mem] mtp.state         15.5      88.2      16.3
[mem] tracked        15029.6   15069.5     360.3
[mem] arena rsv      14440.0   14422.0
[mem] cuda used      15182.2   15214.2   rss 32408 MiB
[mem] untracked        152.5     144.7
[mem] chunk plan: 2048 rows (min free 1252 MiB)
[mem] before prefill scratch: free MiB 1284 / 1252
[mem] == before prefill scratch ==
[mem] category          gpu0      gpu1    pinned
[mem] other              0.0       0.0      23.7
[mem] w.dense          652.0     652.0       0.0
[mem] w.experts      12600.0   12600.0       0.0
[mem] w.shared          63.8      63.8       0.0
[mem] w.router          80.6      80.6       0.0
```

## Check
```
CHECK: FAIL
.ff 256 t 1 grid 0: three launches 63.0 us, fused 66.0 us (+4.7%)
ff 256 t 2 grid 0: three launches 83.9 us, fused 91.4 us (+8.9%)
ff 256 t 4 grid 0: three launches 133.4 us, fused 152.3 us (+14.2%)
ff 256 t 6 grid 0: three launches 189.3 us, fused 207.8 us (+9.7%)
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
parity {'same_ids': False, 'same_as_cold': False, 'cold_vs_ref_first_diff': 55, 'n': 64, 'resume': 3999, 'expect_resume': 3999, 'ref_ttft_s': 0.31893029797356576, 'adopt_ttft_s': 0.45668506901711226, 'ref_tps': 90.18732886875286, 'adopt_tps': 93.60891339869598, 'job_ms': 4354.0, 'job_tokens': 4000, 'jack': 'JACK p1 1 0 4000'}
bggen {'same_ids': False, 'n': 64, 'first_diff': 25}
isolate {'error': None, 'same_ids': True, 'n': 400, 'alone_tps': 128.47854831974863, 'with_bg_tps': 94.09862769839017, 'ratio': 0.7324073079048492, 'alone_gaps': {'p50_ms': 0.0, 'p95_ms': 25.9, 'p99_ms': 26.7, 'max_ms': 49.0}, 'with_bg_gaps': {'p50_ms': 0.0, 'p95_ms': 25.8, 'p99_ms': 254.6, 'max_ms': 286.7}, 'bg_rows_during_fg': 640, 'bg_done': 'JDONE i1 0 23999 33935 length', 'stat': 'JS mode=FULL_SPEED fg=4399 pool=3:23999 jobs=0 share=0.25 chunk=128 free=1009,977 slices=129 adopted=1 failed=0'}
catchup {'first': 'JACK c1 4 0 4000', 'second': 'JACK c2 4 3999 4300', 'reused': 3999, 'resume': 4299, 'expect_resume': 4299, 'second_ms': 400.0}
stop {'done': 'JDONE s1 0 2048 2237 cancel', 'fg_after_ok': True, 'stat': 'JS mode=FULL_SPEED fg=1615 pool=5:2048 jobs=0 share=0.25 chunk=128 free=1051,1019 slices=142 adopted=2 failed=0'}
fault create: {'job': 'JERR f1 fault injection: create', 'same_ids': True, 'resume': 0, 'stat': 'JS mode=RECOVERY fg=4247 pool=- jobs=0 share=0.25 chunk=128 free=1287,1279 slices=0 adopted=0 failed=1'}
fault slice: {'job': 'JERR f1 fault injection: slice', 'same_ids': True, 'resume': 0, 'stat': 'JS mode=RECOVERY fg=4247 pool=- jobs=0 share=0.25 chunk=128 free=1287,1279 slices=1 adopted=0 failed=1'}
```
