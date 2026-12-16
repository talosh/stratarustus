# Seamless compaction in the production server

Files for `terminal/serve/` of the Strata server that production runs (not part of this repository's build):

- `seamless.py`, `seamless_memory.md`: copy next to `server.py`.
- `server-seamless.patch`: `cd terminal && patch -p1 < .../server-seamless.patch` (re-apply after a server update,
  like the `/v1/feed` patch).
- The engine must have background sessions (`seamless-rtx` or `seamless`).

Opt-in per request: header `X-Strata-Seamless: 1` (chatus on the ikuri branch sends it when `/health` reports
`"seamless": "opt-in"`). Settings: `STRATA_SEAMLESS` (off | opt-in | all), `STRATA_SEAMLESS_START` (40960),
`_URGENT` (75 % of the context), `_RETAIN` (16384), `_MEMORY` (4096), `_MIN_GAP_S` (90), `_MAX_S` (900),
`_IDLE_WAIT_S` (20), `_PREWARM` (off; 1: only the thinking of the newest `_KEEP_THOUGHTS` replies is sent, on every request, and the next prompt is read ahead as soon as a reply ends, so the request resumes - needs the engine with checkpoints at thoughts), `_KEEP_THOUGHTS` (2: a compaction keeps the thinking of the two most recent replies, 0 keeps all; a request's
`X-Strata-Keep-Thoughts: N` takes precedence, chatus sends its `[context] keep_thoughts`), `_DIR` (records and journal). Status: `GET /v1/seamless`. How it works: docs/SEAMLESS_COMPACTION.md §6.5.
Live test: `bench/serve/seamless_live.py`.
