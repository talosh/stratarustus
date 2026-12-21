# Seamless compaction in the production server

Files for `terminal/serve/` of the Strata server that production runs (not part of this repository's build):

- `seamless.py`, `seamless_memory.md`: copy next to `server.py`.
- `server-seamless.patch`: `cd terminal && patch -p1 < .../server-seamless.patch` (re-apply after a server update,
  like the `/v1/feed` patch).
- `server-seamless-pictures.patch`: on top of it, `cd terminal && patch -p2 < .../server-seamless-pictures.patch`
  (lets a read-ahead carry pictures; without it a conversation with a picture is re-read on every request).
- The engine must have background sessions (`seamless-rtx` or `seamless`).

Opt-in per request: header `X-Strata-Seamless: 1` (chatus on the ikuri branch sends it when `/health` reports
`"seamless": "opt-in"`). Settings: `STRATA_SEAMLESS` (off | opt-in | all), `STRATA_SEAMLESS_START` (40960),
`_URGENT` (75 % of the context), `_RETAIN` (16384), `_MEMORY` (4096), `_MIN_GAP_S` (90), `_MAX_S` (900),
`_IDLE_WAIT_S` (20), `_PREWARM` (off; 1: only the thinking of the newest `_KEEP_THOUGHTS` replies is sent, on every request, and the next prompt is read ahead as soon as a reply ends, so the request resumes - needs the engine with checkpoints at thoughts), `_KEEP_THOUGHTS` (2: a compaction keeps the thinking of the two most recent replies, 0 keeps all; a request's
`X-Strata-Keep-Thoughts: N` takes precedence, chatus sends its `[context] keep_thoughts`), `_DIR` (records and journal). Status: `GET /v1/seamless`. How it works: docs/SEAMLESS_COMPACTION.md §6.5.
A job gets more of the engine as its conversation fills the context: `STRATA_SEAMLESS_TIGHT` / `_SHARE_TIGHT` (0.60 /
0.50), `_FULL` / `_SHARE_FULL` (0.75 / 0.75), else `WM_BG_SHARE`. From `_HOLD` (0.85 of the context), or when its prompt
does not fit, a request waits for its conversation's running job, up to `_WAIT_S` (300; 0: never); a streamed one gets
`: strata-seamless waiting <seconds>` comments meanwhile. A job whose conversation was rewritten by the client is
cancelled, and one silent for `_ORPHAN_S` (300) yields the slot. A history too long for one summary prompt is summarised
in passes, each folded into the memory of the ones before it (`/health`: `"seamless_oversize": true`); `_WAIT_S` and `_MAX_S` are per pass.

The memory replaces the previous one, so a memory that points back to it ("as recorded previously", "omitted here
for space") has lost what it did not write out. The prompt says so, and such a memory is written once more with
another seed (journal kind `rewrite`; T052, replay: `bench/serve/memory_replay.py`).

Tests without an engine: `python3 test_keep_thoughts.py`, `python3 test_jobs.py`, `python3 test_pictures.py`. Live test: `bench/serve/seamless_live.py`.
