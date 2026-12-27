# Prompt for the session that works on the NemoChonk engine (2026-12-27)

You work on the NemoChonk engine, branch `nemo-engine`. The RTX 5000 machine (two Quadro RTX 5000, 16 GB each, no NVLink) has served your NM78 to NM115 since 27 December 2026, 13:35 UTC. It pays off:
102K tokens are read in 24 s instead of 73, compactions take 103 and 148 s instead of 315 on average. But the engine stopped twice within 13 minutes. Please do 1 to 3 before any new optimization.

**1. Merge `origin/seamless` (UR5K-40) into `nemo-engine`.** Every engine with NM96 but without UR5K-40 can stop with `cuda error 700`, or read a text wrongly without an error, as soon as a request comes while a
background job reads. That includes `nemo-engine` up to 7d634b5 and any service on your side.
- NM96 keeps the `Kit` from one prompt to the next, with the staging threads and their counters `issued` and `sent`. A piece that is given up (NM94) has already sent batches for its next layer, but `kit.batch`
  stayed in front of them. The next prompt used the same numbers again.
- `Stager::wait(c, b)` then returned at once, because `issued` was already past `b`. The cards computed with a slot whose expert had not arrived. If a large number happened to stand at `list[2]` (`ex2.cuh`), the
  kernel ran through memory for about 40 s until the card reported a fault.
- The fix is one line in `read_until` (`chunk.rs`): after `drain`, `kit.batch` goes on from `sent`.
- The rule: a batch number is never used twice while the `Kit` lives. It would be safer if `Stager` gave out the numbers itself.

**2. Close the gap in the tests.** `nemo_run --agree` gives pieces up, but then reads long ones. Experts are copied ahead for those, so the threads are in front of the cards and nothing shows. What is missing: right behind
every piece that is given up, a short addition (64 to 1,300 tokens) that continues the conversation. `bench/serve/giveup_check.py EXE IDS_FILE` does this through the server's protocol. The faulty engine stops at the
first addition, the fixed one read 24 of 24 (`bench/runs/ur5k40`). Please make it one of your standard checks and run it with busy processors too (`busy.sh`), because it depends on how late the staging threads are.

**3. Let such an error show at once.** A count at `list[2]` above `ROOM` (`exps.rs`) can only be wrong data. Report it through the `late` word instead of following it. And log one line when a piece is given up (job, tokens,
block): our log did not show what had happened before the error.

**4. Speed: a piece that is given up spoils the choice of experts in VRAM.** Found by reading the code, not measured. `Tier::learn` counts a use in row r with 2^(r/256), and `pass` brings the scale back at the end of the
chunk. After a piece that is given up `pass` is never called. A use in the last of 4,096 rows then counts 65,536 times one in the first, and with 32,768 rows 2^128 times. A small calculation with a piece given up after
half the layers: all 6,867 most valuable experts then come from the layers already read (half of them before). The lent slots are filled again by that order, just when the chat's reply starts.
- Idea: keep `heat` and `uses` as they were when the chunk began (some 180 KB) and take them back when it is given up.
- Test: the speed of a reply right behind an interrupted piece of 4,096 and of 32,768 tokens, old and new in turn.

**5. What the service says about your next steps** (13:38 to 13:51 UTC, contexts of 34K to 146K tokens):
- Replies: 151 t/s alone (median of 56), 63 t/s beside a compaction (median of 17).
- Compactions: 74 of 103 s and 104 of 148 s go into the question and the writing of the memory (41K and 47K tokens read, 2,080 and 4,615 written), the rest into reading the new conversation. So "replies and a compaction's
  writing in one window" from your list in `docs/NEMOCHONK.md` would help most here.
- `WM_NEMO_ALONE=0` changes nothing on these cards (144, 143, 151 t/s against 144, 155, 152). `ram_check`: 8.7 us a unit against 7.0 for the fast ones; `WM_NEMO_PLACE` not tried. More in `bench/runs/ur5k39`.

**Rules:** the same tokens and quality as now; anything lossy only behind a switch and with the owner's OK. Nothing above SSE4.2 on the CPU, kernels for sm_75. Test beside busy processors: 24 threads serve many other programs
here. The service runs with `WM_BG_CHUNK=4096 WM_BG_WIN_ROWS=0 WM_NVLINK=0` and a context of 196,608. Write every experiment into `EXPERIMENTS.md`, push to `origin/nemo-engine`, and name the commit that is ready. Please do not
install anything on the RTX 5000 machine: the session there tests it on the real cards and swaps it in with the owner's OK.
