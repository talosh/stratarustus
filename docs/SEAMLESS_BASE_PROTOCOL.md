# Seamless: the server's per-request cost, and the `strata_base` protocol (T069)

Both lines (RTX `seamless-rtx-base`, P5000 `seamless-mem-t052`) carry the same change in `tools/seamless/server/`.

## The cost (measured in use, 2026-12-22)

A long chat sends its **whole history with every request**, including each step of a tool loop. Measured in use: a 75 MB
request of 28k messages. The server parsed it (0.6 s), then hashed all 28k messages at least twice (about 1.3 s a pass:
`json.dumps` of every message plus SHA-256 for the cumulative chain `prefix_hashes`, which `seam.view`, `observe` and the wait
each call). About 3 s before prefill, growing with the chat. Reproduced here with a synthetic 88 MB / 28k-message body:
parse 0.49 s, one plain pass 1.36 s (`bench/serve/server_overhead.py` measures the server end to end).

## Measured on the real server (CPU only, upstream's mock engine, the real tokenizer and template; `bench/serve/server_scale.py`)

A 28,000-message history (66 MB body) with a compaction record that replaces all but the last 42 messages (view: 49,255 tokens,
the same in every row), the server's wall time per request with the engine replying at once (`bench/runs/rust-server/g0/`):

| | cold (first sight) | same body again | next turn (parsed anew + 1 message) |
|---|---|---|---|
| production code, 2026-12-22 | 3.84 s | 2.54 s | **2.62 s** |
| with the hash chain taken over (Part 1, no client change) | 2.28 s | 0.86 s | **0.85 s** |
| next turn as a tail with `strata_base` (Part 2, 100 KB body) | | | **0.08 s** |

What remains of the 0.85 s is the JSON parse of the 66 MB body and the server's own normalisation of every message
(`openai_to_messages`); Part 2 removes them with the body.

## Part 1: the hash chain is taken over, not recomputed (no client change)

`prefix_hashes` is a cumulative chain, so a request that continues a conversation seen a moment ago needs only the hashes of
what is new. `seamless._chain` keeps the last `STRATA_SEAMLESS_HASH_KEEP` (3) lists with a signature of each message (the
fields `_canon` reads: role, content, tool_calls, tool_call_id, name) and takes over the common start of a new list.
Signatures are frozen copies for parts and tool calls (the server replaces tool-image references while it prepares a
request; that must not reach the cache). Same hashes as before (`test_jobs.HashCache`), 88 MB / 28k messages:

| | before | now |
|---|---|---|
| a pass over the whole history | 1.36 s, at least twice a request | first request 1.5 s, the same list again 0.03 s |
| the next request (parsed anew, 2 messages added) | 2.7 s or more | **0.11 s** |
| a slice `orig[:b_orig]` | 1.3 s | 0.04 s |

`STRATA_SEAMLESS_HASH_KEEP=0` turns it off. The 0.5 s of JSON parsing remains with the whole-history protocol.

## Part 2: `strata_base`, the client sends only what follows the compacted part

After a compaction the server answers with `X-Strata-Seamless: compacted; replaced=K; prompt=N; base=<64 hex>` (`base` is
new; `replaced` was there). `<base>` is the hash of the client's first K messages: the key of the compaction record that
replaces them. A client that holds that header may send the next request as

```json
{"messages": [ ...only the messages from index K on... ],
 "strata_base": {"key": "<base>", "k": K}, ... }
```

with `X-Strata-Seamless: 1` as always. The request is then small (the view's tokens, not the whole chat); the 75 MB request
and its parse are gone.

**How the server reads it.** `Seamless.expand(req, messages)` puts K stand-in messages in front (`_strata_base` marks them;
the K-th carries the key). The list then has the indexes and the hash chain it would have had with the whole history:
`prefix_hashes` gives `None` for the stand-ins but the last, whose hash is the key, and continues the chain from it (the chain is
cumulative, so the hashes of the later messages are the same as with the whole history). `view`, `observe`, job planning
(`b_orig`, `cut_key`) and the next compaction need no change; the next compaction summarises the old memory plus the tail
(`j.prev`), exactly as before (`test_jobs.Bases`). The stand-ins never reach a prompt: a view that would contain one raises
`BaseLost`.

**Refusals.** `409 {"error": {"type": "strata_base_lost", "code": "strata_base_unknown"}}` when the server holds no record with that key
and k (it restarted without `records.json`, the record was dropped past the 64 kept, `STRATA_SEAMLESS_DIR` changed), when
the field is malformed, or when seamless is not on for the request. Nothing else happens: the client sends the whole history.
`/health` says `"seamless_base": true` when the server understands the field.

**What the client owes.**
- Keep the whole history locally, always. The base is a transport shortcut; the originals stay with the client.
- Send a base only when messages [0:K] are exactly what the server saw (it replaces them by its memory and its copy of the
  system messages): if the client edits, drops, reorders anything in the first K messages, changes the system prompt, or compacts on its own,
  it must send the whole history without `strata_base`. (Without a base the server notices by itself: the chain no longer matches the record.)
- On 409 `strata_base_unknown`: forget the base, resend the same request whole, once.
- Check that the server took the base: a server without the protocol ignores the field and answers from the tail alone, without an error (a
  roll-back while the client runs). A 2xx reply to a request with a base must have `base=` in `X-Strata-Seamless`, or `job=waiting` (a held request sends its
  headers before the compaction is done); otherwise discard the reply and send the whole history.
- The hash leaves `reasoning_content` out: dropping old thoughts does not change the first K messages.
- Tools, sampling and `chat_template_kwargs` are sent with every request as before.

## Deploying

Server only, no engine change. In the install's `terminal/`:
`cp seamless.py seamless_memory.md serve/` (from `tools/seamless/server/`, back up the old ones), then
`patch -p1 < tools/seamless/server/server-seamless-base.patch` (it applies on top of `server-seamless.patch` and patches 0001-0003,
checked with offsets of 4 lines on the older seamless-only server.py), then restart the profile.
Roll back: restore the backed-up files. A client that never sends `strata_base` is unaffected by the patch.
Client work: `docs/prompts/chatus-seamless-base.md`.
