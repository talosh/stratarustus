# PS kernels on an RTX 6000 (sm_61 build): correctness only

`bench/prec/ps.sh build` + `ps.sh kernels` on card 1 of the 2x RTX 6000 host, with production running on the same cards
(idle at the time), 2026-12-15. The code is the `p5k-speed` commit these files came with; `config.txt` shows its parent, because the run used the uncommitted tree.

- **Valid:** every new kernel is bitwise equal to the one it replaces in int8, x2f, x2 and split (`l0.txt`, and
  "every candidate bitwise equal" at the end of `verdict.txt`), and the scripts work end to end.
- **Not valid for the P5000:** the speeds. 72 Turing SMs with more cache, Pascal machine code, and a software power cap at
  times (`config.txt`: throttle reason 0x4). The P5000 numbers come from docs/prompts/p5000-speed.md into `bench/runs/ps/`.
