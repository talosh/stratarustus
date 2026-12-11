# deploy: Q6 behind `llama-ctl`

- `run.sh <96k|128k|144k|252k>`: starts upstream `terminal/serve/server.py` in front of `strata-wm --serve` on :8080
  (embeddings :8095), under the GPU lock. Needs `STRATA_API_KEY` or `CODER_API_KEY`.
- `stratarustus@.service`: one instance per context size. `llama-ctl` (host admin script, not in Git) selects it.
- Install directory (`/nvme/stratarustus-prod`): `bin/{strata-wm,run.sh}`, `terminal/` (copy of the pinned, patched
  upstream), `venv/` (its `requirements.txt`), `pack/tokenizer/` (`strata_tokenizer.extract_hf(<tokenizer-compat>,
  pack, pre="qwen35")`), `config/`, `logs/`, `home/`, `VERSION`.
- Build: `WM_CUDA_ARCH=sm_61,sm_75 cargo build --release -p strata-wm`, then `tools/check_isa.sh`.
- Check a running server: `bench/serve/api_smoke.py` (start with `WM_SERVE_TRACE=ids`), `bench/serve/ctx_check.py`.
