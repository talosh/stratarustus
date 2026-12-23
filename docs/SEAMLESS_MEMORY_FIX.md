# Seamless memory: older facts lost in a rewrite (T052) — the fix on the P5000 line

Found on the RTX 6000 line 2026-12-21 (`docs/rtx6000/EXPERIMENTS.md` row T052 there, branch `seamless-rtx-nvlink`); ported here
on branch `seamless-mem-t052` (from `seamless-mem` 36df86e, which has the same bug). Port checked offline only (below); the engine
checks were done on the RTX line, because the change is in the Python server, not in the engine.

## The bug

Each compaction writes a new memory that **replaces** the previous one (the previous one is discarded). The memory prompt never said
so, and asked for "at most five bullets per section". The model then wrote things like `Locker 1 … Locker 48 — see previous memory`
or `omitted here for space but present in prior memory`; those values were gone for good, and recall of them failed from then on.

Evidence (RTX line): a 35-minute soak had one such memory (compaction #16) and recall fell to 15/25. The real production journal of
that host had four such memories of one conversation. Replay of the memory-writing step (three real memories with 42-48 listed
values + 21 tool turns, same seeds, interleaved): old prompt wrote every value in 7/18 runs (480 of 882 values lost, 10
back-references); new prompt 17/18 (46 of 882 lost). The back-reference check below flagged all 14 lossy outputs and none of the
complete ones. With prompt and rewrite together, a 358-turn soak: 31 compactions, 0 failed, task recall 14/14, facts 16/16.

## The fix (two parts, both in `tools/seamless/server/`)

1. **`seamless_memory.md`**: says the memory replaces the previous one, forbids pointing back to it, asks for every entry of a
   list of values written out (no ranges, no "..."), and counts a list of values as one bullet.
2. **`seamless.py`**: `points_back(memory, previous)` finds a phrase by which the new memory newly refers to the old one
   (`as recorded previously`, `see the previous memory`, `omitted for space`, ...; bracketed citation tags are ignored; a phrase
   the previous memory already contained does not count). Such a memory is written **once more with another seed**
   (`Job.retries`, journal kind `rewrite`); a second memory is taken as it is. The wait limit is counted per pass and retry.

Tests without an engine: `cd tools/seamless/server && python3 test_jobs.py && python3 test_keep_thoughts.py` (37 and 21 tests, OK on
this branch, 2026-12-22). Replay against a live engine: `bench/serve/memory_replay.py` (old/new prompt arms; needs a staging server).

## Deploying it on the P5000 production

`seamless.py` reads `seamless_memory.md` from **its own directory** (`HERE / "seamless_memory.md"`), so both files must be installed.
`tools/seamless/deploy_sc144.sh` copied only `seamless.py`; it now installs and backs up `seamless_memory.md` too (`install`,
`rollback`). No engine change, no restart of anything but the server (`llama-ctl use rc2-144k` restarts the profile).
Look in `terminal/serve/` of the install for `seamless_memory.md` after deploying, and in the server log for
`the memory points back to the one it replaces ... writing it again` (a rewrite happened) and the journal for kind `rewrite`.

## What is not covered

- A memory that loses values without pointing back (e.g. silently dropping a list) is not detected; the prompt change is what
  helps there (17/18 complete in replay).
- The rewrite costs one more summary job (about the time of the first) in the roughly one compaction in twenty it fires on.
