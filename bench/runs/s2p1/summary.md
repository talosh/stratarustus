# S2P-1..5: branch rtx6000-s2 (8277424) on 2x P5000, and p5k-s2 (T014/T015b on)
Binaries: RC2 `target/rc2-d7a9eb0` (sha 066fbd25), s2 `target/s2` (sm_61). Fixtures src-8k/32k/96k, 400 new, WM_Q8_PLANES=1 WM_GRAPH=1.
- s2p1: gates + ABBA vs RC2 (dirs rc2-a, s2-a, s2-b, rc2-b, s2-c, rc2-c, s2-d; 96K resident s2-96k, rc2-96k; det-*.txt; turns-*.txt)
- s2p2: WM_ATTN_SCMP / WM_GDN_REC arms (32K, order base scmp rec both both rec scmp base; 8K both/base; det-both.txt)
- s2p3: WM_MOE_CONC / WM_QSA_CONC arms (8K greedy + MTP)
- s2p4: WM_SM32 (test switch, since removed) window-test arms, wt.txt
- s2p5: final p5k-s2 binary (T014/T015b default): window-test, det.txt, 32K
Results and decisions: EXPERIMENTS.md S2P-1..4.
