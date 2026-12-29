Tools of the P5000 work (UR5K-48 to 70). They run from `bench/runs/ur5k48/raw` on the machine in service, whose texts are not in Git.

- `trial.py`: two or more ways (`WM_TRIAL` numbers, see `nemo_trial` in `kernels/nemo_chunk.cu`) in turn within one load: replies and additions at a depth. The most exact comparison here: +- 0.5 %.
- `two.py`: engines in turn, a load each. `depth.py`: one conversation deeper and deeper, replies at each depth.
- `kl.sh` with `examples/nemo_kl.rs`: next-token distributions against the default's. Only the model's own turns can tell kernels apart: on other text two identical runs differ by 0.3 to 0.7.
- `rp.sh`, `rp.py`: timeline of replies alone, by kind of kernel (nsys). `tl.sh`, `tl.py`: the same for reading. Launching a window's graph takes 1.8 ms under nsys and 0.06 without: take that gap off.
- `as_service.sh`: with the right to become a deadline thread, as the unit gives it.
- Counters of single kernels (nvprof, CUDA 12.9) need driver 575.64.05 on Pascal: UR5K-62.
