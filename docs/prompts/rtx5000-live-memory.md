# Prompt for the session on the RTX 5000 machine: rule fix, and the live question judged by facts (NM156)

Repo `talosh/stratarustus`, branch `nemo-engine`, commit: the one the owner names. Only `strata-api` differs from 6bd8125; the engine is the same. Swap it in only with the owner's OK.

**What was wrong:** when the user changes a standing rule, the server could put the old rule back although the model had written the new one. Seen with the question asked in the conversation
(`STRATA_SEAMLESS_LIVE=1`, off with you). Two of the causes ("DROP 5, SET 5: ..." on one line; two texts under one number) can also hit the way by records, which you use.
Nothing to set: the fix is in the program.

**Checks done here** as two imitated RTX 5000s, for 6bd8125: `serve_check.py`, `bg_check.py` with 32K and 144K, copying beside a reading job, `giveup_check.py`: all good.
For the server: 73 unit tests, `seam_live_check.py` 30 of 30, 88 answers of the real model.

1. **Look back, no cards needed:** in the journal or log, find compactions whose "standing instructions were lost or reworded: put back" followed a message in which the user changed a rule.
   Say how many of them put back a rule the user had replaced.
2. **Judge the live question again, by facts and not by the number of new entries.** UR5K-39 rejected it for 5 to 7 new entries against 18 and 39. Here it also adds fewer entries (9 against 19),
   because it extends old ones (15 against 6), and it lost none of the new facts and fewer old ones. Our texts are generated and simpler than yours, so this has to be shown on real conversations:
   - Take the two conversations of UR5K-39 and, if there are any, two newer ones. Ask by records, with `seamless_memory_live.md`, and with `seamless_memory_live_walk.md`
     (`STRATA_SEAMLESS_LIVE_FILE=<file>`), two samples each. Not in the running service.
   - From the messages that leave, list beforehand what must not be lost: values, ids, paths, the user's rules, decisions, open tasks. Count for each way how many of them stand anywhere in the memory after it,
     how many of the memory before are gone, and which values stand nowhere in the text (it was 9 of 87).
   - Report the three counts for each way, with examples of what was lost. No private text in the repo: counts only.
3. `STRATA_SEAMLESS_LIVE` stays 0 until the owner has seen these counts. What it would bring: about 8 to 11 s less lost reply time per compaction (NM153).

**Points 1 and 2 are done (UR5K-47): the live question and `walk` lose too much, `STRATA_SEAMLESS_LIVE` stays 0.**

4. **Open (NM157), quality only, when the cards are free with the owner's OK:** the same four conversations and the same 71 facts with the question asked where the older part ends. Prompt: the view up to the first
   message that stays, without that message and all behind it, then `tools/seamless/server/seamless_memory_cut.md` as the user's message, no thought, "Changes to the memory:" as before; two samples each. It has the
   same places to fill as the live question, but no `{cut}`. The model then cannot write about the newest work. Compare with the counts there are: by records 72 of 72 new facts, 32 of 32 that stand nowhere else.
   Time does not count yet: the engine reads the whole older part again. If it keeps as much as the way by records, the engine gets resume points near the cut; if not, the idea is dropped.
