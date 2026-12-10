# A2 brief: API front end (session `mvp-api`)

Lead: the main session (branch `main`). You own **A2** of `docs/MVP_PLAN.md`. Read `AGENTS.md`, `docs/MVP_PLAN.md`,
`crates/strata-wm/src/serve.rs` (the engine protocol, header comment) and upstream
`upstream/strata/terminal/serve/server.py` (StrataEngine, ~line 880-3100) first.

## Goal
OpenAI-compatible API on this host backed by our engine: upstream's Python server (tokenizer, Qwen4 chat encoding,
thinking, tool calls, streaming) driving `strata-wm --serve` over the line protocol.

## Setup rules
- Work in the worktree `/mnt/StorageMedia/dev/stratarustus-api`, branch `mvp-api`; push there at checkpoints. Never push to `main`.
- `upstream/` is a symlink to the lead's pinned upstream checkout: **read-only**. If server.py needs a change, prefer
  fixing the engine side (`serve.rs`, which you own on this branch); otherwise a patch file under `patches/` + a note.
- Python: run with `/home/agent/strata-0229/terminal/.venv/bin/python` (read-only use; never `pip install` into it). If
  something is missing, make a separate venv under `/mnt/StorageMedia/agent/venvs/` and say so in your status.
- **Production must not be touched**: no edits under `/home/agent/strata-0229`, `/home/agent/Strata-data-qwen4`,
  `/mnt/ssd_cache/Strata-data-0229`; do not stop or restart anything already listening (8080, 8095). Use port **8097**,
  bind 127.0.0.1.
- The repo is PUBLIC: no host paths, API keys or hostnames in Git. Commit a template `config/serve/*.json.template`
  with placeholders; the real config lives in `/mnt/StorageMedia/agent/stratarustus-serve/` (outside Git).
- **GPUs are shared with the lead.** Every command that loads the engine runs under
  `flock /mnt/StorageMedia/agent/gpu.lock <cmd>` and releases it promptly (start, test, stop; no idle engine left
  holding VRAM). Do most development against server.py's `--engine mock` where possible.
- Build: `cargo build --release -p strata-wm` in the worktree (its own target dir). Model files:
  `/home/agent/Strata-data-qwen4/models/qwen4-35b-a3b/trunk40-UD-Q6_K_XL.gguf` +
  `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` (read-only); tokenizer
  `/home/agent/Strata-data-qwen4/packs/qwen4-35b-a3b-ud-q6_k_xl/tokenizer`. Env for the engine:
  `WM_Q8_PLANES=1 WM_GRAPH=1`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Tasks
1. A launcher (`tools/serve.sh` or similar) + config template; the server starts our engine and reaches READY.
2. Find and fill protocol gaps: commands or INFO fields server.py expects that `serve.rs` lacks (VRAM, SAVE/RESTORE,
   cache commands, ...). Implement minimal correct answers or clean refusals in `serve.rs`; list them.
3. Smoke suite (script under `bench/serve/`, runnable by the lead): `/v1/models`, health; `/v1/chat/completions`
   non-stream and stream; thinking on / off; a tool call round trip; client disconnect → engine STOP; a second turn of
   the same conversation reuses the state (RESUME in the engine log); a prompt over the context (2048 today) → clean
   error, engine still up; greedy (`temperature: 0`) answer equals `strata-wm generate` ids for the same token prompt.
4. Measure through the API: TTFT and decode t/s, greedy and sampled, on 2-3 chat prompts; compare with production's
   published numbers only from its logs (do not load production).
5. Keep `docs/mvp/API_STATUS.md` current: Done / NEXT / BLOCKED / QUESTIONS FOR THE LEAD.

Do not change engine kernels or `wm-engine` (the lead and the context session own those). Stop and write your status
when A2 is done; the lead merges.
