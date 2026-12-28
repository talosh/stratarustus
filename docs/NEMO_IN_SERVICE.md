# NemoChonk in service on the two RTX 5000s: what the log shows (2026-12-27)

For whoever optimises the engine or the server next. Engine `b0da244575f8` (5b1ba46, NM127 to NM139, sm_75), 192K context, one agent's real work.
Raw numbers: `bench/runs/ur5k44/` (compactions, requests, steps, pauses, config). Ledger: UR5K-44 to UR5K-46.

**Unverified in the sense of AGENTS.md rule 2:** periods of real work compared with each other, not the same prompts in turns.
"Reply time lost" = reply time beyond 15.5 ms a step for replies that overlap a compaction: an estimate. Few replies per phase.

## News of 2026-12-28, 11:40 UTC: nine hours on the fixed engine, and the look back asked for in NM156

- **No engine error from 02:16:14 to 11:15:07 UTC** (`646da9102ab4`). Of the first 112 compactions all 112 prepared conversations were taken over. Median 68 s (32 to 153), nine over 100 s.
  In the last 500 requests: replies alone 157 t/s, wholly beside a compaction 71 t/s, about 43 s of reply time lost to a compaction, first token never later than 6.4 s. Real work, unverified in the sense of rule 2.
- **11:15:07: the whole machine reset** without a shutdown and without a word in the kernel's log, during compaction #114. Cause unknown; nothing points at the engine, nothing rules it out.
  The service came back by itself, ready after 4 minutes (the packed experts in `/dev/shm` were gone), with its 64 records. The seamless `journal.jsonl` ends in 3,635 zero bytes: a line that was never written out.
  Whoever reads it has to skip that line.
- **Look back (NM156, point 1): none of the rules put back undid a change of the user's.** 10 of some 460 compactions put back 67 rules, 48 of them after a memory written whole. In one of the ten the user had asked
  for a change shortly before, but the model had not written it: it had only added a note to the old rule. The others: the model shortened a rule, changed its date, left it out, or put a note of its own behind it.
- **What the guard does not see:** the model wrote "superseded by ..." behind rules the user had typed, because of a text in an automatic prompt. The guard rightly put the rules back, but the model had changed
  the Objectives in the same sense, and these stay. So the memory now says both. NM156 takes off notes in square brackets only; these stood behind a dash.
- **Updates that go astray:** 10 of 113 were stopped and asked again (nine stops for counting on past the last entry, two for writing the whole memory again; #99 was stopped twice). Mostly noticed after 100 to 200 tokens, 18 to 50 s after
  the start with the reading; one after 5,749 tokens, 82 s after the start. One update (#26) met the limit of 8,192 tokens as well and lost the end of its list: 28 changed, 16 added, none dropped.
- **Point 2, the live question on real conversations: it loses too much (UR5K-47).** Four real compactions, two samples each, 71 facts listed beforehand:

| | by records | `live` | `walk` |
|---|---|---|---|
| New facts in the memory afterwards | 72 of 72 | 44 of 63 | 28 of 62 |
| Of these, facts that stand nowhere else afterwards | 32 of 32 | 9 of 25 | 4 of 32 |
| Refused, names no change | 0 of 8 | 1 of 8 | 2 of 8 |
| Values of the memory before that are kept | 63 % | 80 % | 81 % |
| Values nowhere in the text (nearly all roundings, none invented) | 13 of 719 | 20 of 450 | 28 of 264 |
| First word (nothing held but the conversation) | 10 s | 2.4 s | 2.4 s |

  (Refused answers are not in the first two rows.) **Where it goes wrong:** in one conversation all four live answers describe the newest piece of work, most of which stays in view, and leave out most of the three finished ones before it, with the
  watches they set. The question names the message where the older part ends; the model does not keep to it. Generated texts did not show this (NM156: 100 % everywhere).
  In another, `live` had everything once and three lines of generalities the other time. Refused answers describe the changes in prose instead of DROP, SET and ADD.
  By records more of the old memory goes: of old values 37 % are gone against 19 to 20 %. Whether they were still needed was not judged.
- **The rule fix (NM156) changes nothing here:** all 21 accepted answers give the same memory with the server in service and with 19fb098. The fault did not come up in these conversations; no harm seen either.

## Look at this first: a card stalled and the engine ended (2026-12-28 00:01:46 UTC)

`a card waited too long for its own experts in MoE call 0; no routing from MoE call 5 within 5 s`. Once in 2.5 hours. The server started the engine again by itself (ready at 00:02:19); the reply under way
(2,883 tokens long, prompt 131,812) and compaction #20 were lost. Log before it: `bench/runs/ur5k44/error_0001.txt`.

- It happened within 24 s of the start of a compaction (question of 48,288 tokens, 0 held, a new session; share 0.7, then 0.65) beside a sampled reply at 131,812 tokens. No new message in the kernel's log.
- The same words as in NM114, whose failures were the ballast's; there is no ballast here. NM114 also says that an RTX 5000 (24 pairs of SMs) is open to the L1 / shared memory split at 8 rows, not measured there.
  **A guess, not checked:** with NM127 the blocks of a compaction's piece wait on the cards as well, beside those of a reply's window. Do `beside()`'s counts of waiting blocks take both together?
- Not known: rows of the window, whether a piece was waiting at that moment, whether the engine before (`1fe8b0eaf730`) can do it. A dump of both when a wait ends by the clock would tell next time.

**Most likely found and fixed (NM151):** the guess is right in kind. A copied window of 16 rows left a waiting block on each of the 48 SMs, a piece's fetch needs a whole one, and everything behind it stood still.
**Confirmed on both cards** (old kernel: 16 rows beside a fetch stand still; new kernel: all go through). The fixed engine `646da9102ab4` (6e6fe84) is in service since 2026-12-28 02:16:14 UTC. From 00:02:19 to 02:15:34
the old one ran on without the error and finished 30 more compactions.

**Second, smaller:** after compaction #12 the prepared conversation (session 24, 54,873 tokens held) was not taken over, without a word in the log: the request of 60,310 tokens went on from 16,488 and
waited 14.4 s. The other 18 in this run of the engine were taken over. The request had a checkpoint at 54,873 too, so up to there the text probably was the same.
**Asked for in NM152, from the old log:** no other job used session 24. Its lines are: created, "starts with 16488 tokens of the foreground conversation", job sc12p0 (54,874 tokens, 16,488 held; ended with 54,873),
and "session 24 released (54873 tokens)" some 130 lines later. It was whole when the request came, so of the two cases a token that differs is left (no pictures in this log). The new log lines are not in service yet.

## What works

- No request waited for a compaction. 27 of 28 compactions ended well between 21:28:06 and 00:01:46 UTC; the last one ended with the engine error below.
- **Pauses are gone:** longest gap in a reply beside a compaction 0.62 s (least share 0.25) and 0.76 s (0.65); 1 in 100 at 0.10 to 0.22 s. Card test of the engine before: up to 3.5 s.
- **Replies alone are as fast as before:** about 155 t/s, 15.3 to 16.0 ms a step, against 155 t/s and 15.0 ms (30 replies only).

## Least share 0.65 instead of 0.25 (UR5K-45)

| | 0.25 (8 compactions) | 0.65 (first 11) |
|---|---|---|
| Whole compaction, median | 106 s (69-142) | 74 s (53-129) |
| Reply time lost, median | about 49 s (7 of them) | about 36 s |
| Reply while it reads its question | 48 t/s, 55 ms a step (6 replies) | 38 t/s, 57 ms a step (3 replies) |
| Reply while it writes | 88 t/s, 30 ms a step (5) | 76 t/s, 32 ms a step (14) |

The pacing had raised the share to 0.70-0.74 in two of the eight by itself: these took 69 and 71 s.

## What is out of balance, largest first

1. **Other programs that keep the kernel busy.** From 23:10 one broad text search and from 23:15 a second read some 120 GB from a compressed ZFS dataset (by 23:17). Processors 2 to 5 % idle, 28 to 31 % in the kernel
   (ZFS unpacks in kernel threads: about two processors' worth in `z_rd_int` at a glance). Replies beside compaction #12 fell to 21-31 t/s, 67-124 ms a step; the compaction took 221 s and the conversation
   went from 128K to 156K tokens meanwhile. A period with 24 % kernel time around 22:30 slowed replies alone from 14.6 to up to 22.6 ms a step; its cause was not caught.
   The engine's service group has ten times the CPU weight of user sessions since 23:06:21 (UR5K-46); kernel threads are outside of that, and the engine's threads still waited 13 to 19 % of the time.
2. **Long memory updates.** Of the first 11 at 0.65, updates of 2,000 to 3,600 tokens took 53 to 78 s, those of 5,800 to 6,600 took 92 to 129 s (4 of 11). Two in a row met the limit of 6,144 and
   were let go on: one added 39 entries and dropped none (3,711 -> 6,215 words), the next had to clean up.
3. **Reading the question** is the slowest phase for a reply: 38 to 48 t/s against about 155 alone.
4. **The pacing's estimate:** it starts from the growth during the compaction before (first share anywhere from 0.35 to 0.75) and counts writing as engine time of its own, although it shares the reply's windows (NM126).

## Open questions for the engine

- **Why does a reply's step cost about 55 ms while a compaction reads, at a share around 0.35 as well as at 0.65?** If the share set the cost, 0.35 should give about 24 ms. Not measured: experts pushed out of VRAM, or
  transfers standing in line. Emulated RTX 5000s gave 77 t/s for a sampled reply beside a reading piece.
- **Longest pause 0.62 to 0.76 s here, 0.13 to 0.20 s emulated.** `nemo_pause` has not run on these cards.
- **Can the CPU's experts lose less when a few of their threads are descheduled?** A guess: a step waits for the slowest thread. The 24 threads here are shared with other work all the time.

## Answers from the engine side (NM149, NM150; two RTX 6000s that imitate RTX 5000s)

- **The 55 ms a step:** at a share of 0.25 to 0.35 a reply beside a reading job runs at 71 to 81 t/s on a machine with nothing else to do, also with two conversations of 100,000 tokens. Its windows hardly slow down.
  Beside 12 programs that use the RAM it falls to 46 t/s and 46 ms a window with all pauses, and the extra time lies in the experts the CPUs compute. That fits what the service shows; it is not proven there.
- **To check on that machine:** the same reply with and without the other programs. If it holds, moving or throttling programs that use much RAM brings more than any setting of the engine.
- **CPU threads that lose their core** are not waited for since NM112. What is left is sharing cores and RAM; 18 threads instead of 12 do not help and cost 8 % on an idle machine.

## Ideas for the server, none built

- A limit on what one update may add, or an earlier stop when it adds without dropping.
- Pacing that counts reading only. With a least share of 0.65 it matters little.
- `WM_BG_JOINT_DRAFTS=1` while a compaction writes (62 % of a compaction's time in the first six): not tried.

Not run on these cards with this engine: `bg_check.py`, `afterjob.py`, the shares in turns.
