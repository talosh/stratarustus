# Prompt for the chatus session: stop sending the compacted part of the chat (`strata_base`)

You work in the chatus repository: `git@github.com:talosh/stratachatus.git`, checkout `/nvme/stratachatus`, start from `main` at
`9c13ca7` (0.5.68) or later. The work is already written and tested as a patch; you review it, land it, and run one live test.

## Why

Every request carries the whole chat, also each step of a tool loop: 75 MB / 28,000 messages in use. The strata server replaces the
old part by its own memory anyway. With `strata_base` chatus leaves that part out: the server's time before the prompt is read falls
from 0.23 s (Rust server) or 0.85 s (Python server) to 0.04-0.08 s, and nothing grows with the chat any more.

## The protocol (all of it)

1. `/health` has `"seamless_base": true`: the server takes the field. Otherwise nothing changes.
2. A reply's header `X-Strata-Seamless: compacted; replaced=K; prompt=N; base=<64 hex>` (maybe `; job=...`) means: the server holds the
   first K messages of the list you sent in compacted form, under that key. K always counts from the start of the WHOLE chat.
3. The next request may send `messages = chat[K..]` plus `"strata_base": {"key": "<64 hex>", "k": K}`. The system message is among the
   first K: do not send it again. Tools, sampling and thinking fields are sent every time, as before.
4. `409` with `strata_base_unknown`: the server no longer holds it. Send the same request whole, once.
5. A request that is held for a running compaction answers `on; job=waiting`, without `base=`. That is normal: keep the base.
6. A server that does not know the field ignores it and answers from the cut chat, WITHOUT an error (possible when a server is rolled
   back while chatus runs). So a 2xx reply to a request with a base must have `base=` or `job=waiting` in the header; if not, throw
   the reply away and send the whole chat.

## What the patch does (4 files, no change to the app's flow)

- `src/api/wire.rs`: each cached message gets a signature of everything except `reasoning_content` (the server's hash leaves thinking
  out, and chatus drops old thinking every turn). `WireCache` keeps the current base with the signatures of its K messages. A base is
  used only when those K signatures still match, so an edit, a retry, our own compaction, another chat or another server drops it by itself:
  there is no list of events to keep up to date. The base is not saved to disk: after a restart the first request is whole.
- `src/api/client.rs`: `stream_request_as` sends the tail when it may, and handles rules 4-6. Only the main chat (`request.wire`) uses
  a base. Summaries, /btw, memory and sub-agents never do, and never touch the main chat's base.
- `src/api/types.rs`: the type of `ChatRequest::wire`. `src/app.rs`: /usage shows "N of M messages sent".
- `CHATUS_SEAMLESS_BASE=0` turns it off.

## Steps

1. `cd /nvme/stratachatus && git status --short` must print nothing. If it prints something, stop and ask the owner.
2. `git switch main && git pull --ff-only && git switch -c feat/strata-base`
3. `git apply --3way /nvme/stratarustus-data/handoff/chatus-strata-base.patch`
   (on another machine, ask the owner for this file). If it conflicts, resolve it so that every rule above and every new test still holds.
4. Read the whole diff. Look for: a path that sends a tail without `strata_base`, or a base used by anything but the main chat.
5. `cargo fmt --check && cargo clippy --tests && cargo test`: no warnings, no failures (683 passed on 0.5.68; the new ones are
   `api::client::base_tests` and three in `api::wire::tests`).
6. Set the version in `Cargo.toml` to the next patch version, run `cargo build` (updates `Cargo.lock`), add a CHANGELOG entry and one README
   sentence next to the seamless section, with the `CHATUS_SEAMLESS_BASE=0` switch.
7. Commit (`perf(api): leave out what the server holds compacted`), with the AI attribution CONTRIBUTING.md asks for. Push the branch. Do not merge.
8. Ask the owner: "May I run the live test on the strata server on :8080 now? It keeps the server busy for a few minutes." After a yes:
   - `curl -s http://127.0.0.1:8080/health | grep -o '"seamless_base": *true'` must print a match. If not, the server is not updated yet: stop
     and say so. Do not update or restart servers yourself.
   - `cargo test --bin chatus live_strata_base -- --ignored --nocapture` (run it in the background; up to 15 minutes, it waits for a compaction).
     It sends one long chat until the server has compacted it, then the same request whole and cut, and checks that the cut one is less than half
     the size with the same prompt token count and the same reply at temperature 0.
9. Report: the two lines `whole:` and `tail:` of the live test, the commit, and anything you changed in the patch.

## Both machines

The client is the same for the RTX 6000 and the P5000 host, and client and server may be updated in any order: without `seamless_base` in
`/health` chatus behaves as today. Run step 8 once on each host after its server is updated.

## If something goes wrong

Do not repair the server and do not weaken a test. Set `CHATUS_SEAMLESS_BASE=0` (whole chat every time, as before), and report the
command, its output and the server's `X-Strata-Seamless` header.

## A test that fails without the patch too

chatus 0.5.68's own live test `live_strata_stage_preempt_and_activate` (`src/app_context.rs`, near line 3932) fails on this server and is out of date: it expects
`CacheWarmed` as the first event, but `WarmStream` now comes first. Neither the server nor this patch causes it. Fix the test's expectation; do not work around it in the code.
