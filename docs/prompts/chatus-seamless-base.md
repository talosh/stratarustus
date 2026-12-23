# Prompt for the chatus session: send only what follows the compacted part (`strata_base`)

You work in the chatus repository (`/nvme/stratachatus`, Rust, branch `main`). Read `src/api/client.rs` first (the seamless
header handling is around `SEAMLESS_HEADER`, `LAST_SEAMLESS`, `with_seamless`, `probe_seamless`, and `stream_request_as`).

## Why

Today every request carries the whole history, including each step of a tool loop. Measured on a long chat: a 75 MB request of
28k messages; the strata server spent about 3 s on it (0.6 s parsing, then at least two hash passes of 1.3 s) before prefill even
began, growing with the chat. The server now has a protocol that ends this; chatus has to use it. Spec (read it, it is short):
`docs/SEAMLESS_BASE_PROTOCOL.md` in the stratarustus repository (branches `seamless-rtx-base` and `seamless-mem-t052`, file
`docs/SEAMLESS_BASE_PROTOCOL.md`; code `tools/seamless/server/seamless.py`, `expand`).

## What to build

1. `/health` of the server says `"seamless_base": true` when it understands the field (see `probe_seamless`, which already reads
   `"seamless"`). Use the protocol only then, and only with seamless on (`seamless_on()`), and not for summary requests
   (`summary == true` requests never carry the seamless header; they never carry a base either).
2. A response's `X-Strata-Seamless` header can now be `compacted; replaced=K; prompt=N; base=<64 hex digits>` (`; job=...` may
   follow). Parse `replaced` (K, a number of messages of *your* history) and `base` (the key). Remember them as the
   conversation's current base `(key, K)`, next to the stored `LAST_SEAMLESS` string. The header arrives with the response's
   HTTP headers, before the body, also for streams. A header without `base=` (just `on`, or `compacted` of an older server)
   leaves the current base as it is; a later `compacted` header with a larger K replaces it. K never goes down for one
   conversation unless you rewrote history (below).
3. For the next request of the same conversation: send `messages = history[K..]` (everything from index K on, the new
   messages included) and add `"strata_base": {"key": "<base>", "k": K}` to the JSON body (`full_body`). The system message is
   among the first K messages: the server keeps its own copy, so it is not sent again. Keep the whole history locally; only
   the request shrinks. Tools, `chat_template_kwargs`, `reasoning_*`, sampling: unchanged, sent every time.
4. Drop the base (and send the whole history, no `strata_base`) whenever messages `[0..K)` are no longer exactly what the
   server saw: your own compaction (`compact.rs`, the compression ledger), the user editing or deleting or retrying an earlier
   message, a change of the system prompt, switching conversation, resuming a saved session (`resume.rs`), a different server
   or model, a server restart you noticed (health `loaded` flips, connection refused), `CHATUS_SEAMLESS=0`. When in doubt, send the whole.
5. Errors: `409` with `error.code == "strata_base_unknown"`: the server has no such compaction (restarted, record dropped).
   Forget the base and resend the same request whole, once, without telling the user. Any other error: as today.
   A request that fails or is cancelled does not change the base.
6. `/usage` (`last_seamless()`) keeps showing the raw header; add whether the request went out with a base (K and message count sent).
7. Env switch `CHATUS_SEAMLESS_BASE=0` turns the base off (whole history every time, as now).

## Tests (write them before the code where you can)

- Pure functions, no network: parse the header (`on`, `compacted; replaced=300; prompt=6000`, with and without `base=`, with `; job=`),
  build the body from `(history, base)`: the tail messages, the `strata_base` object, no system message when K ≥ 1.
- The base is dropped by each event in item 4, and kept by an ordinary new turn or tool step.
- A mock server (the repo has HTTP mocks) answering 409 `strata_base_unknown` to a first try, then 200 to the whole history: exactly two requests, the second
  without `strata_base`, and the history untouched.
- A request size check: a 28k-message history with a base sends only the messages after K.

## Check against the real server

A staging server with the new protocol will be on `127.0.0.1:8097` when the owner says so (ask; it is not always up). Then:
run a long tool loop with `CHATUS_SEAMLESS=1`, watch that after the first `compacted ... base=` the request bodies fall from MBs to the
view's size, and that a reply with the base equals the reply to the same request sent whole (temperature 0, thinking off).
Do not run on the production server (`:8080`) without the owner.

## Done when

`cargo test` passes, `cargo clippy` is clean, CHANGELOG has an entry, and a long-chat run shows request bodies of a few
hundred KB where they were tens of MB.
