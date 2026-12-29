# STATUS — 2026-12-24 (rc2-144k: unified engine + Rust server, seamless at 147,456, exact MTP depth 3, thinking T 1.0)

## Two Quadro P5000s: NemoChonk in service since 2026-12-29, the present engine since 09:10 UTC (UR5K-48 to 70)

- Engine `adcc103d1251` (this branch at 1fab660, sm_61), server as before, 192K context, profile `nemo`. What it does and what limits it: [docs/NEMO_ON_P5000.md](docs/NEMO_ON_P5000.md).
- **Prompts are read with inputs of 8 bits (`WM_NEMO_BYTES=3`, the owner's choice of 2026-12-29);** the engine's own default stays exact. In service: 55,253 tokens at 1,949 t/s, the reply at 105 t/s, one request.
- First two hours in service (09:25 to 11:26 UTC, `/metrics` and the server's log, not an A/B test): 613 engine requests, no error, restart or Xid. Replies of 100 tokens and more: median 98 t/s, beside compactions 64 (slowest tenth 28);
  2,000 to 8,000 new tokens at a median of 1,533 t/s. 15 compactions of 112 to 210 s, a third of the time. One switched early at 182K (the conversation grew by 50K meanwhile): 63,120 tokens read in front, first word after 35 s.
- Beside a compaction of 45,000 tokens (`live_job.py`, 100K deep, exact mode) replies lose 17 s; 112 s with the engine of the night before.
- Checked: 21 kernel tests on drivers 575 and 580, unit tests, `nemo_kl` to 114K tokens, given-up pieces CLEAN, job beside replies; no AVX. **Not run with this engine:** `bg_check`, `serve_check`, and none of the safety tests
  with inputs of 8 bits (the owner chose to test in service). `run-nemo.sh` counts a compaction's reading at 1,500 t/s (900 before).
- Back to the engine before it: `bin/strata-wm.bak-14` with `run-nemo.sh.bak-14`.

## RTX 6000 machine: NemoChonk in production since 2026-12-29 04:57 UTC (owner: "get the best Nemo we have in production for now")

- `llama-ctl use nemo` (= `use 192k nemo`; unit `stratarustus@192k`), :8080 as `mistral_nemo`, embeddings :8095 on the CPU, 192K context, NVLink on, both cards whole. Engine and server: c7a5212, whose code is `seamless` 146e885. Install `/nvme/stratarustus-prod/nemo` (launcher in Git: `tools/serve/nemo/run-nemo-rtx6000.sh`), called by the production `run.sh`; compaction settings as on the RTX 5000 machine.
- **Back to Qwen4: `sudo llama-ctl use 144k q6`** (its engine and settings are untouched; it also deletes Nemo's 46 GiB in `/dev/shm`). Files before the change: `/usr/local/bin/llama-ctl.bak-20261229-nemo`, `bin/run.sh.bak-pre-nemo`, `/etc/agentctl/model-map.bak-20261229`.
- Replies, 4 short prompts, greedy, two drafts, there and back: with NVLink 270 and 275 t/s (last rounds), without 264 (the first run without it hit its time limit: one run only). `bench/runs/rtx6000-prod/speed-nvlink.log`.
- Checked with exactly these settings (`checks.log`): `serve_check`, `bg_check`, given-up pieces CLEAN, 30 of 30 tokens as the CPU reference, chunks as windows with NVLink. In the live service: `api_check` all good; new text of 44K / 63K / 186K tokens: first token after 6.5 / 9.6 / 30.9 s, the next turn after 0.12 / 0.16 / 0.33 s; one real compaction (started at 128K, done in 59 s; the request at the switch had its first token after 3.6 s; facts kept; single run).
- Open: beside a compaction replies fall to 46-70 t/s, as the share (0.65 to 0.75) is the RTX 5000s' setting; a smaller one should do here (untested). `llama-guard` and `trainctl` do not list the size 192k: no backstop restart by the guard (systemd restarts the unit itself). No pictures.

## NemoChonk (in `seamless` since 2026-12-26; in service on the RTX 5000 machine)

**2026-12-28, `nemo-engine` merged into `seamless` (NM116 to NM155):** the engine in service on the RTX 5000s (6e6fe84, NM151 confirmed on both cards) plus log lines for a prepared conversation that is passed over (NM152).
- **Where the service loses time (NM153):** replies slowed down, mostly beside compactions, 18 to 23 % of all work; new text up to the first token 14 %. Kernels have little left to give.
- **Merged after it (NM156, `strata-api` only; the engine is the same):** a rule the user changes is no longer put back by the server's own guard (12 to 17 % of the answers asked in the live conversation; fixed for both ways).
  The checks left out on the RTX 5000s for 6bd8125 pass here as imitated ones: `serve_check.py`, `bg_check.py` (32K, 144K), copying beside a reading job, `giveup_check.py`.
- **Judged on real conversations (UR5K-47): `STRATA_SEAMLESS_LIVE` stays off.** New facts kept: 72 of 72 by records, 44 of 63 live, 28 of 62 with `walk`. The rule fix gives the same memories there as the server in service.
- **Next:** (1) the same question asked where the older part ends, without the newer messages in view (NM157: undecided on generated texts, to be judged on real ones); (2) the prepared
  conversation that differs by a token; (3) for the service to try: `STRATA_SEAMLESS_START=135168` (NM155, a model's 1.5 to 3 %). Wider shared windows do not pay (NM154).

**2026-12-27, a compaction's reading waits for the reply (NM127; contains UR5K-41 to UR5K-43):**
- **A background piece waits after any of the model's 40 blocks**, so the reply goes on in between: longest pause 0.14 to 0.16 s (before NM133) instead of 1.2 (pieces of 4,096) or up to 3.5 (16,384), and a request no longer throws a piece away.
  `WM_BG_LONG` (16384): the length of such pieces, 0: as before; then `WM_BG_CHUNK` counts again beside a reply. `WM_NEMO_HOLD` is gone.
- **Measured as RTX 5000s, in turns, against what is in service there** (pieces of 16,384 in one go, share 0.45): longest pause 3.85 -> 0.20 s, sampled reply 64 -> 77 t/s, a job of 40,000 tokens done after 16.5 -> 16.1 s,
  with a **share of 0.25** (0.33: 69 t/s, 0.45: 58). `WM_BG_LONG=8192`: pauses of 0.06 instead of 0.1 s, reading costs 14 % more.
- **The reply does not stand in line behind the piece's copies any more (NM132):** first window after a pause 27 -> 14 ms, reply and piece together -8 % (as RTX 5000s 43 -> 23 ms at the longest, -2 %).
- **Short additions borrow fewer slots (NM130):** addition and reply together -1.2 to -1.7 %.
- **A piece also waits in the middle of a block (NM133):** steps of 54 instead of 108 ms as RTX 5000s, longest gap in a reply 170 -> 128 ms.
- **Checkpoints take 5 instead of 23 to 32 ms (NM134):** first token after 90 new tokens 264 -> about 240 ms alone, 338 -> about 315 beside a reading compaction (as RTX 5000s).
- **Changing between conversations (NM137):** first token 580-584 -> 375-377 ms (to one of 9,000 tokens), 490-506 -> 368-371 (back to 26,000), as RTX 5000s: page-locked buffers and threads for the way to RAM, no debugging memory.
- Tried without gain: other thresholds for drafts (NM138), another split between CPUs and PCIe for short additions (NM135), the drafter trained further (NM136: about +1.5 %).
- **Short additions are at the limit of the RAM:** 90 tokens miss some 2,000 half or whole experts, which the CPUs need 100 to 120 of 180 ms for; another order of work (NM140) and another choice for VRAM (NM141) do not help, the HTTP server adds 5 ms (NM139).
- Checked: unit tests (engine 14, server 25), prompts in chunks as in windows, repeated windows the same to the bit, `nemo_pause`, reference 29 of 30 tokens, `serve_check.py`, interrupted pieces (`giveup.sh`) alone and beside 24 threads, Qwen4 10 of 10, no AVX; the kernels are those of 13af298.
  `bg_check.py`: one of its comparisons failed in the first run, not in the second, and not in 24 conversations of `afterjob.py` made to provoke it (NM127).

**2026-12-27, replies beside a compaction (NM126, with NM118 and NM122):**
- **A reply and a writing compaction share their windows** instead of taking turns: sampled reply 100.6 -> 143.7 t/s, the compaction's writing 110.0 -> 140.7 t/s (RTX 6000s at 16 GB a card, no NVLink); as RTX 5000s
  66.6 -> 99.7 and 69.5 -> 85.7. Same distributions. `WM_BG_JOINT=0`: as before; `WM_BG_JOINT_DRAFTS` (2): drafts for the compaction. While a compaction reads, it still works between the reply's windows (`WM_BG_SHARE`).
- The drafter names tokens by use (NM118, +0.4 %), the output layer uses the request's min_p (NM122, +1.0 % for sampled replies).
- Checked: kernel tests 20 of 20 on RTX 4000 and RTX 6000; unit tests (engine 14, CPU kernels 3, server 25); both architectures build, no AVX; repeated windows the same to the bit; `serve_check.py`, `bg_check.py` (now also: both conversations after shared windows as if read afresh), `api_check.py` all good; `giveup.sh` CLEAN alone and beside 24 threads; Qwen4's tokens 10 of 10 the same. CPU reference: 28 of 30 tokens; the engine before gives 28 or 29 (token 26 flips between runs), logits off by 2.1e-2 in both. Not run on RTX 5000s: `docs/prompts/rtx5000-nemo-126.md`.

**2026-12-27, for the RTX 5000 machine (NM124, NM125, contains UR5K-40):**
- **`cuda error 700`:** the fault shows here too: the engine without UR5K-40 stops at the first addition behind an interrupted piece, this one reads 24 of 24, alone and beside 24 computing threads. The staging
  threads now give out their batch numbers themselves, so none can come twice. `bench/nemochonk/giveup.sh` belongs to the standard checks.
- **Wrong data shows at once:** a slot without an expert ends the request with a message that says so, instead of a fault on the card 40 s later. The server logs each piece that is given up.
- **Replies right behind an interrupted background piece:** +13 % over 160 tokens with long pieces, +6 % with pieces of 4,096.
- The packed experts file stays valid.
- Checked: kernel tests 19 of 19 on RTX 4000 and RTX 6000; unit tests (engine 13, CPU kernels 3, server 25, API server 72); both architectures build, no AVX; reference 29 of 30 tokens, logits off by 2.2e-2 as before; prompts in chunks as in windows; repeated windows the same to the bit; `serve_check.py`, `bg_check.py`, `api_check.py` all good; Qwen4's tokens 10 of 10 the same; `giveup.sh` CLEAN alone and beside 24 threads. Not run on RTX 5000s.

**2026-12-27, NM78 to NM115, in `seamless` and in service on the RTX 5000 machine since 13:35 (UR5K-39: long texts read three times as fast there):** the figures here were measured on RTX 6000s held to 16 GB a card without NVLink; "as RTX 5000s" = fewer units and slowed memory (`bench/nemochonk/as5000.sh`), not the real cards. Figures of that kind before NM114 are about 9 % too good; comparisons hold.
- **Take this version or a later one to cards with fewer units, not 0ac50c0 or anything since NM104 before it:** a kernel that waits inside could keep the experts it waits for from starting (NM114). Shown on an RTX 4000 at 6 to 8 rows; an RTX 5000 is open to it at 8 rows by the same rule. NM57 to NM77, in service there, is not affected.
- **Sampled replies:** at temperature 1 drafts are drawn from the drafter's distribution, exact as before: +3.0 % on the same texts at 16 GB, +3.3 % as RTX 5000s (NM113).
- **Prompts:** all products of a chunk on the tensor cores, chunks of up to 32K (NM80 to NM94): a new 98K prompt 36.2 -> 16.4 s, as RTX 5000s 37.3 -> 20.8 s. **New text behind a long conversation (tool results):** 98K deep, 512 to 4,096 tokens 0.41 to 1.15 s, -40 % (NM95, NM96); now bound by RAM.
- **Replies:** attention on the tensor cores (NM78, NM79), graphs that last (NM103), exchanges and memory queues (NM104 to NM106), fewer launches in attention blocks (NM110): 98K deep -8 % a window against NM77.
- **Busy processors (UR5K-34):** the pool waits for no thread that lost its core (NM112): beside 24 computing threads 10 -> 79-89 t/s, beside 12 199 -> 215-227; idle the same.
- **RAM (NM111):** where the experts lie in RAM costs 1 to 2 % here, up to 10 % after a swap. `WM_NEMO_PLACE=1` moves them at the start; off by default, as one start made it worse. **On the RTX 5000 machine run `ram_check` first:** with 4 modules on 3 channels a CPU a part of its RAM may be much slower, and then it can pay there.
- **For the RTX 5000 machine:** its kept experts file stays valid; compare `WM_NEMO_ALONE=0` there (NM105); larger background pieces cost far less a token now (1,024: 0.55 ms, 4,096: 0.27; `WM_BG_CHUNK`), and the pace's reading rate should go up.
- Checked (NM115): kernel tests 19 of 19 on RTX 6000 and RTX 4000; unit tests (engine 13, CPU kernels 3, server 25); reference 29 of 30 tokens, logits off by 2.2e-2; prompts in chunks as in windows; repeated windows the same to the bit; `serve_check.py`, `bg_check.py`, `api_check.py` all good; Qwen4's tokens 10 of 10 the same; both architectures build, no AVX. KL 1.3e-3 = noise (NM109). **Not run:** on RTX 5000 / P5000, over NVLink, near 192K.

**2026-12-27, findings since then (NM116 to NM119), no change to the engine's code:**
- **A drafter trained for several drafts in a row (NM117):** 10 % more drafts kept on unseen texts; +1.9 % replies in a first engine run that still needs repeating in turns. Only weights change (a small GGUF in front of the model's files); they are not in Git. Tools: `bench/nemochonk/train/`.
- **The drafter's token list by use instead of by id (NM118):** 24,576 tokens name more than today's 65,536. Speed not measured yet; next step.
- **Fewer bits (NM119, NM142):** 7 and 6 bits by plain rounding cost visible quality and can bring 3 and 5 % at the very most; not built.
- **Small leftovers (NM143 to NM146):** the small kernels, the graphs' capture, the stopping rule for drafts, a drafter trained further and both drafters side by side have nothing left to give. What holds a window up are the big products, the CPU's experts and, deep in a conversation, the search for keys (0.8 to 0.9 of 13 ms at 98K, NM146); shared by both cards it saves 0.5 % (NM148, not taken). Why a reply beside a compaction that reads takes 55 ms a step on the RTX 5000s: here only other programs that use cores and RAM do that (71 -> 46 t/s, NM149), not the length of the conversations and not the share; to be confirmed on that machine.
- **The RTX 6000 machine went down at about 10:48 UTC** during tests on all three GPUs and the CPUs. No GPU, kernel or disk error in the log; the power controller's last shutdown cause reads 0 (usually: power cut). All three cards and both CPUs together were measured near the supply's 980 W before: **do not load all three GPUs and the CPUs at once.** Hidden states and texts for the training survived; the experts' cache in `/dev/shm` is rebuilt by the next start.

**2026-12-26, in `seamless` (NM57 to NM77; in service on the RTX 5000 machine since 13:11):** faster replies at 16 GB a card without NVLink (RTX 6000s), quality rules unchanged. Each step was measured there and back (EXPERIMENTS.md): the experts beside the mixer (NM59), drafts by how sure the drafter is (NM60, NM61, +7.5 %), exchanges inside the kernels (NM62, +9 %), routing and placement (NM66 to NM69), exponents in two bits (NM71, +3.8 %; +5.1 % with as many experts as fit an RTX 5000), a conversation's memory that grows (NM72, +6.7 % with room for 144K), fused exchange kernels (NM73 to NM75, 9.68 -> 8.97 ms a window). Single runs of the merged version: 14 fixed texts with copied drafts 245 t/s; **100K deep 140 t/s, 10.3 ms a window** (two rounds; NM56's version had 97-100 t/s and 15 ms, not interleaved); 98K tokens read at 1,705 t/s, 256 / 1,024 / 4,096 more there in 0.65-0.70 / 1.1 / 2.5 s (`bench/nemochonk/deepread.sh`). Checked: L0 10 of 10 on two card types, unit tests, reference 30 of 30 tokens, `serve_check.py` and `bg_check.py` all good, Qwen4's tokens 10 of 10 the same, both architectures build, no AVX. Not checked: RTX 5000 / P5000, NVLink, long runs at full context. Captured windows now take 86 MiB a card at most (`bg_check.py`), so `WM_NEMO_MARGIN_MIB=320` would do instead of 448. Next: choosing the keys and the attention sums deep in a conversation.

**2026-12-26, long prompts (NM55, NM56), in `seamless`:** a 116K text reads at 1,580 t/s against 1,075 and no longer slows with depth; replies 100K deep 97-100 t/s against 84-86 (16 GB a card, no NVLink, RTX 6000s). `WM_NEMO_SELECT=0`: the old way. Checked: L0 9 of 9 on two card types, both architectures build, no AVX. reference 29 of 30 tokens, `serve_check.py` all good. `bg_check.py` all good and Qwen4's tokens 10 of 10 the same (run right after the push, on the pushed version); not run on RTX 5000 / P5000, nor over NVLink.

**2026-12-26, in `seamless`:** drafts copied from the text (NM49) with a main-matrix kernel for up to 16 rows (NM50): whole code edits +28 to +41 % (170 -> 214-244 t/s) on fixed texts, other text unchanged; exact acceptance; `WM_COPY=0` turns it off. Checked: L0 9 of 9 on two card types, reference, server checks, Qwen4's tokens 10 of 10 the same, both architectures build, no AVX. Merged with `seamless` 37e9c12 (UR5K-10 to 12); on the merge: unit tests (API 63, engine server 24), `api_check.py`, `serve_check.py` all good. Not checked: RTX 5000 / P5000, NVLink. Next: prompt reading.

Nemo 95B (Unsloth UD-Q8_K_XL) replies on two RTX 6000s held to 16 GB each at 124-128 t/s with two drafts, 94-97 without (NM14; greedy, four short prompts). Prompts: a new 4K text at 1,612-1,855 t/s, 16K at 1,766-1,883; read again 2,084 / 1,906 (NM23). **Without NVLink (the layout in work): replies 143-146 t/s on short prompts (NM36), 156-160 behind 4K (NM34); a new 4K prompt in 2.2-2.3 s (~1,800 t/s), 256 tokens in 0.46 s (NM44, NM45);** plan in docs/NEMOCHONK.md, "Next steps". The main matrices are held in **8 bits by default** (owner's decision 2026-12-25; lossy: KL 2.0e-3 against 1.1e-3 noise, perplexity x1.0008, +13.5 % replies at 16 GB without NVLink, NM29, NM32); `WM_NEMO_BITS=12` gives the file's weights. **Watch:** the RTX 6000 in slot 2 fell off the PCIe bus twice on 2026-12-25 (Xid 79). Since the restart at 19:56 UTC, with GPU fans at 100 % and the NVLink bridge taken out by the owner, the same load ran through.
Upstream on the same file and cards: 29-35 t/s, prompts 88-119 (NC4). Sampling works (NM42: 141 t/s at the usual settings, exact top k). **Serving works through `strata-wm --serve` (NM43: checkpoints, sampling, penalties, logprobs; `bench/nemochonk/serve_check.py`).** **Background compaction works (NM46), and `strata-api` serves the model to chat clients (NM47): `bench/nemochonk/api.sh start`.** Missing: pictures. Next: a run on the RTX 5000s. **When the NVLink bridge is back: rerun `--agree` and the prompt speeds, its exchange was reworked without it.** RTX 5000 / P5000 not run. Production is off for this work and does not start by itself (`sudo llama-ctl use 144k q6`). Owner decision open: the newer engine and server in the RTX 6000 machine's production.

## RTX 5000 machine: NemoChonk on trial since 2026-12-26 02:44 (owner-directed)

- **Since 2026-12-28 02:16:14 UTC: engine `646da9102ab4` (6e6fe84, with NM151) in service, least share 0.65 (UR5K-45).** Back: stop, `bin/strata-wm.bak-12`, start. Before it, from 2026-12-27 21:28:06: `b0da244575f8` (UR5K-44), one engine error. What the log shows and open questions for the engine: `docs/NEMO_IN_SERVICE.md`. Further back, to the engine before NM127: the same with `.bak-10` of both `bin/strata-wm` and `run-nemo.sh`.
- **Since 2026-12-27 17:12:14 UTC: engine `1fe8b0eaf730` (NM118 to NM126, UR5K-41, UR5K-43), server `56837d491b95` (UR5K-42)**, pieces of 16,384, compactions start at 126,976. All card tests passed. Back to
  the engine before (`f57052c53560`): stop, the three `.bak-9` files (`bin/strata-wm`, `bin/strata-api`, `run-nemo.sh`), start.
- Live on :8080 as `mistral_nemo` ("Mistral Nemo"), llama-ctl profile `nemo` (unit `strata-nemo.service`, install `/home/agent/stratarustus-nemo`, copies in `tools/serve/nemo`), UD-Q8_K_XL + its drafter
  on the cache SSD. **Back to Qwen4: `sudo llama-ctl use rc2-144k`; its settings and files are unchanged.** `trainctl` does not know the profile.
- **Since 05:20:27: context 192K** (196,608), origin's NM49 to NM56 and UR5K-13 to 17: a conversation takes card memory as it grows; a rebuilt one starts from a copy; compactions write changes instead of
  the whole memory; Nemo has its own marks and pace (`run-nemo.sh`). Off 05:06:47-05:19:26 for the check, 35 s more for one setting. Start 35 s instead of 197: the packed experts stay in `/dev/shm`
  (46.2 GiB of RAM; `llama-ctl` deletes them when the profile changes; delete them by hand when the model or the packing changes).
- Checked (`bench/runs/ur5k13`, one run): copied and grown conversations give a fresh read's tokens (20 of 20 each); new text at 1,383-1,433 t/s; two real compaction jobs in 54 and 65 s alone. **Not checked:** a
  conversation near 192K, a whole compaction through the server with the new settings.
- **Before, 02:47-05:06:** compactions #3 to #5 took 462, 628 and 953 s, requests waited 5 to 210 s for one, and #6 had a request waiting when the service was stopped after 11 minutes. Memories had
  grown to 10K tokens because the tidying pass never ran and each was written whole at about 28 t/s. Twice the log showed other load: at 04:42-04:46 replies fell to 4-11 t/s with about 11 batch jobs on the CPU.
- **2026-12-26 05:43-06:52, seven compactions live:** no request waited for the first four; replies 88 t/s (median) without one, 40 beside. Memories by changes lose too much (UR5K-15, 19, 21, 22: the sixth kept
  8-45 % of its references), and a changed thinking level cost two whole re-reads (UR5K-20). Fixed (UR5K-18 to 22), in service since 13:11.
- **Since 13:11:43: engine `39e199d13766` (NM57 to NM77), server `760f6a9205e0` (UR5K-18 to 22)**; off for 4 min 40 s (L0 on both cards, packing 122 s, a lost memory update done again). Replies 90-130K deep 95 ->
  138 t/s, beside a compaction 43 -> 64 (UR5K-24, same conversation, not interleaved). The first three compactions took 450, 426 and 567 s because good updates were
  refused; a request waited 72 s for the third.
- **Since 13:50:14 also server `52d42bddebee` (UR5K-23) and `STRATA_SEAMLESS_DROP_RATIO=2` (UR5K-25):** a request waits 2.1 s on average (4.2 before), a step of the agent takes 12 s (19; 16 s from 20:45 to 23:00, UR5K-34: with under 10 % of the processors idle replies fall from 140 to 79 t/s, beside a compaction to 44). 71 compactions to 23:48
  in 180-603 s; 25 were overtaken by bursts of reading or lost their update, and ended early: 70 s of waits an hour, the longest 118 s (#32) and 97 s (#71), two updates refused each.
  **#35, #67 and #102 recorded next to nothing: the agent's memory has gaps from 18:19 to 18:26, 23:02 to 23:08 and on 27 December 03:51 to 03:59 (136, 80 and 135 messages; UR5K-31, 33, 37); #57 (21:36) lost 13 entries (UR5K-32).
  Since #66 (23:05) chatus's own messages stand among the standing instructions, which nothing can drop: at 07:07 on 27 December 123 entries, 7,010 words (03:10: 102, 6,000), more than the 4,915 of a whole memory; facts and decisions last one
  or two compactions (UR5K-36).** On 27 December at 01:43 a parked conversation was read again after a memory extraction: 70 s (UR5K-35). Every 3 hours chatus extracts memories (requests of 27,650, 2,649 and
  959 tokens at 16:17): the agent stood still for 41 s. One wait of 59 s at 13:57: a changed thinking level reads the whole conversation again. Back: the
  `.bak-5` files.
- **Since 14:00:23 on 27 December (owner-directed): engine `f57052c53560` (NM78 to NM115, UR5K-35, UR5K-40), server `92b2790a3604` (UR5K-26 to 38, since 13:35),
  `run-nemo.sh` of UR5K-39** (FINISH=1, PACE 0.45-0.75, pieces of 4,096, LIVE=0). A 100K conversation is read again in 24 s instead of 73, 4,096 new tokens behind it in 1.6 s instead of 3.3; 200 MiB free a card at
  191K with a second conversation (UR5K-39). The saved memories hold the 40 standing instructions of 26 December 22:59 again (46 before, 9 of the 40 lost at 08:07, UR5K-38); the file from before is `records.json.bak-6`.
  Undo: stop, the `.bak-6` files in `bin/` and `run-nemo.sh.bak-6`, start (32 s; the packed experts are the same).
- **Engines with NM96 but without UR5K-40 must not serve:** `88605cb55c57` stopped at 13:41 and 13:48 with `cuda error 700`, and from 13:39 to 13:52 it may have read some additions behind interrupted
  background pieces with wrong experts, without an error. `origin/nemo-engine` up to 7d634b5 has the flaw. Check: `bench/serve/giveup_check.py`.
- **12:05:41 to 13:33 on 27 December the chat stood still: chatus, not the server.** Its `web_fetch` crashed on a page that came compressed without being asked for (a cut inside a character), and the turn waited for
  a result that never came. Fixed in chatus 0.5.83 the same day.
- Undo: stop, delete `/dev/shm/nemo-q8kxl.experts` (the old packing has another size), the `.bak-4` files in `bin/` and `run-nemo.sh.bak-4`, start (~200 s).
- **Next log review:** `the memory is updated with` (entries dropped), `the changes cannot be used`, `pace: need`, `a request is waiting`, `starts with .. tokens of the foreground`; time per compaction, waits
  over 10 s, prompt at the switch against 167,936, free card memory (74 MiB at least in the check).
- chatus learns the context size only when it starts (its own summary would begin at 135K): restart it after a change. The server now sends `X-Strata-Context` with each chat reply; a prompt for its session was given to the owner.
- Undo: `llama-ctl use off`, the `.bak-3` files in `bin/` and `run-nemo.sh.bak-3`, `/usr/local/bin/llama-ctl.bak-20261226-192k`, `llama-ctl use nemo`.

## In production (since 2026-12-20 06:00, owner-directed)

- **2026-12-25, thinking levels by model family (built, not deployed):** the server reports `reasoning_efforts` and `thinking_off` and maps every effort word to a level the model has
  (docs/RUST_SERVER.md). Qwen4 unchanged: 109 requests give the same prompts as production's build, API parity 584 comparisons with the same 12
  known differences, compaction parity 105 of 105. NemoChonk's levels: off, low, high, xhigh (NM47).
- **2026-12-25 12:11, first look at UR5K-9 in production (log and journal only, nothing changed):** new conversation, 14 compactions 10:57-12:10, 0 failed, 0 emergencies, all 8 sections in every
  memory. **But memories do not level off:** 2,543 tokens at #1, 6,117 at #7, 8,920-10,206 from #9 on (cap 10,240); #10 and #13 came out cut (3 and 6 entries put back from the memory before). `## Tool calls`
  grows without a limit (11 entries / 107 words at #1, 62 / 1,492 at #14, 46% of the memory) while the trimming takes background sections first: from #9 to #14 Facts went 703 -> 204 words, Decisions
  1,146 -> 366. Compactions take 276 s on average (187 s before), run 88% of the time and free 12.9K tokens each. **Open:** limit `## Tool calls` and trim it before Facts and Decisions (not built).
- **2026-12-25 10:40 (owner-directed): production = `30c7a2c`** (engine e0c3602c as before, server 6469a40b): UR5K-9. Compaction had failed from 02:43 on (41 failures, context full at 03:57, agent stopped)
  because memories grew into the length limit. The newest record got 45 cut entries back (`records.json.bak-before-repair` is the old file). Undo: production off, `bench/p5k/update.sh undo memory3`,
  `sudo llama-ctl use rc2-144k`. **Next log review:** `EMERGENCY`, `kept from the one before`, `is kept`, `tidied`; journal `carried`, `emergency`; memory tokens against 6,144 and the cap of 10,240.
  chatus must not shorten old tool results on a seamless server (its `make_room`; the prompt for its session was given to the owner).
- **2026-12-24 19:40 (owner-directed): production = `0ed98a3`** (engine e0c3602c as before, server 4281bd94): new compaction memories (UR5K-8): prompt v2 updates instead of rewriting, tool results over
  1,500 characters masked, standing instructions put back in code, a tidying pass every 5th compaction or over budget. Start and pacing are the marks of 21 Dec again: the later start of
  13:03 (UR5K-7) had a compaction running 89% of active time against 47%. Undo: production off, `bench/p5k/update.sh undo memory2`, `sudo llama-ctl use rc2-144k`.
  Only short checks were run (owner: evaluate in production). **Next log review:** `instructions were lost or reworded`, `CURATING`, `the memory is tidied`, `the tidied memory is not used`, `long tool
  results left out`; journal kinds `curated` and `done` (`restored`, `masked`); time per compaction and share of active time against 187 s / 47%, freed 14.7K, memory words against 2,457.
- **2026-12-24 13:03 (owner-directed): production = `45435a5`** (engine e0c3602c, server 9cb0b01a): origin/seamless-rtx's reply kernels (UR5K-6: +6.8% empty, +9.5% behind 32K, same
  tokens; its draft stop rule is off, `WM_MTP_RULE=0`, no gain here) and later compactions (UR5K-7: the next one 20,480 tokens after the last, 65,536 to 81,920; urgent mark 117,964).
  Off 11:53-13:03. Undo: production off, `bench/p5k/update.sh undo later`, `sudo llama-ctl use rc2-144k`.
  **Next log review**, against 24 Dec 00:23-11:33: active time with a compaction running (47%), tokens freed (median 14.7K; 21 of 88 under 5K), urgent switches (4 of 88), failed background
  jobs (2), lowest free memory (81 MiB), replies with / without a job (95 / 171 t/s). The gain of the later start is a replay's (`bench/p5k/pace_replay.py`: about -5% reply time).
- **2026-12-24 00:23 (owner-directed): production = `13983c4`** (engine 1e1002eb, server 86e7cb0a), with origin/seamless-rtx's prompt kernels (UR5K-5: +1 to +5% here).
  The engine had stopped on 2026-12-23 23:38 because a prompt read ran out of card memory; that no longer ends it (UR5K-3). Compaction memories had grown to their
  limit and lost their last sections; the server now takes old background entries out (UR5K-4). Off 23:43-00:23. Undo: `bench/p5k/update.sh undo oomfix`.
  **Next log review:** `reading the prompt again`, `back to paged KV`, `older background entries left out`, memory lengths (should stay under ~8,000 tokens).
  Open lead: a 256-token prompt takes 0.63 s here against 0.16 s on the RTX 6000s, mostly outside the prompt kernels.
- **2026-12-23 15:04 (owner-directed): production runs on two Quadro RTX 5000** (Turing, 16 GB, no NVLink bridge yet) in place of the P5000s. Engine 99f83a98 (sm_61 + sm_75, same
  source as 2452f93d), `WM_SPEC_LENIENT=0` added (these cards default to lossy 0.3), depth 3 (5 is not faster, UR5K-2). Prompts x2.1-2.2, replies x1.2-1.7 (UR5K-1).
  **Watch:** free card memory (173 MiB before a demotion in the full-card test) and power (the 230 W limit is reached). With the bridge: `bench/p5k/rtx5000.sh same` again.
  Build for these cards only with sm_75 in `WM_CUDA_ARCH`. Back to the P5000s: `docs/prompts/rtx5000-swap.md`.

- **2026-12-23 13:50 (owner-directed): the unified engine and the Rust server run here** (on the P5000s until 14:02) (`5d8d15f`, engine 2452f93d, server c3e5ed52), after 1.5 h off for the checks
  (ledger UP5K-1..6, `bench/runs/unified-p5k`). Same tokens as b5dd04ee on 10 / 10 requests, no slower, at most 15.8 GB per card in the full-card test (16.2 GB once in a staging
  session). New: three compaction fixes from the production log (UP5K-3 parked state preferred, UP5K-4 no job from an overtaken view, UP5K-5 a memory at its limit goes on);
  `WM_BG_SPEC=1` (memories written 39-95% faster); thinking temperature back to 1.0 (owner). `WM_SHORT_ROWS=0 WM_TAIL_WIN=0`: T028 stays off here (UP5K-6, fewer top-1 matches).
  Checked on the RTX machine as well, with the cards held to 16 GB (T090: same tokens as the old engine up to 112K, no OOM), but before UP5K-3..5.
  **Next: review the production log** against 2026-12-21..23 (160 compactions: median 328 s, 31 memories cut at the limit, 15 anchor re-reads, ~504K tokens): look for
  `the memory met its limit`, `no new job: a compaction landed`, `restore`/`fresh` with a large `common`, time per compaction, gaps between replies, free memory.
  Optional: chatus sending `strata_base` (`docs/prompts/chatus-seamless-base.md`): the server's part of a turn 0.4 -> 0.05 s at 32,000 messages.

- **2026-12-21 late: engine b5dd04ee (EM7, branch `embed-cpu` = `seamless-mem` + EM7)**: embeddings on the CPU through the new
  SSE serving path (6 threads, nice 10): query ~15 ms, 8 x 430 tokens ~2.1 s (reference path 56 ms / 19 s), 1 - cos vs
  reference 3.8e-13, LLM decode unaffected (-0.6%, noise). GPU embedding path kept, opt-in. docs/EMBED.md.
- **2026-12-21 evening: engine 5d513ba8 (SC144-11)**: background jobs can demote the foreground KV mid-reply, reserve 556 MiB
  held 120 s after a summary job, two parking slots (side conversation kept); **embeddings on CPU** (SC144-12,
  `serve/embed-cpu.toml`). Staging short checks PASS; production smoke PASS. Next: production log review (refusals,
  waits, anchor re-reads, `the conversation left for a parked one`, paged decode t/s after mid-reply demotion).
- **2026-12-21: engine 725f326f (`65d175d`) adds SC144-9 parking** (the conversation an unrelated request leaves is parked as a pool
  session and adopted when it returns; `WM_PARK=0` off) **and SC144-10** (`run-rc2.sh`, 144k only: compaction START 65536, RETAIN 12288).
  Both tested in production (owner); look for `foreground conversation parked`, `adopted parked session`, compactions per hour.
- **2026-12-21 23:43: engine `seamless-mem` 302df9b1 (`d91e210`)** in the q6-rc2 install (backup `bin/strata-wm.bak-before-sc144mem`,
  `VERSION.bak-before-sc144mem`; config unchanged). SC144-5 shared drafter card-1 scratch, SC144-6 background page pool
  only before generating (sessions 72 / 56 MiB per card, were 276 / 300), SC144-7 background reserve (= `WM_BG_MIN_FREE_MB`
  492) while jobs run + foreground demotion when a session is short, SC144-8 checkpoints kept across an adoption. Short
  staging checks only (owner: the long check runs in production); production smoke PASS. **Next: review the production log**
  (refused compactions, `foreground KV demoted`, crashes, `adoption keeps`, restores after switches, decode t/s while paged)
  against the 2026-12-20 day (83 refused compactions, 2 crashes, 23 large re-reads in 12.7 h).

- **Profile `rc2-144k`** (new in `llama-ctl`, `trainctl`, `llama-guard.sh`; backups `*.bak-20261220`): context 147,456, KV auto,
  engine `seamless-144k` 5b2668d0 (`beaada0`), `seamless.py` 21c2c2ab (`db9ba25`), upstream patch 0003, config
  `serve/strata-rc2-144k.json`: exact MTP acceptance at depth 3 (`WM_SPEC_LENIENT` unset; 06:00-today ran l03d5, switched back by
  the owner because replies repeated themselves a lot; config `6f484a84`, backup `*.bak-20261220-before-exact`) and
  `sampling_thinking: {temperature: 0.98}` (non-thinking keeps the card's 0.7 / 0.8 / 20 / presence 1.5);
  `STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.25` in run-rc2.sh. Install / rollback: `tools/seamless/deploy_sc144.sh`
  (files `*.bak-before-sc144`), then `llama-ctl use rc2-96k`. The other rc2 profiles share the new engine and seamless.py
  with their old configs. Smoke: staging `bench/runs/sc144/final-smoke` PASS; production after the exact switch: smoke PASS (thinking T=0.98, non-thinking T=0.7, no lenient line).
- **Ledger SC144-1..4** (EXPERIMENTS.md, runs `bench/runs/sc144/`):
  - SC144-1: 144K with background compaction runs on the P5000s (118/118, 0 failed compactions, 15.7 GB per card, sessions 254-300 MiB).
  - SC144-3: the background view stops before the oldest thought still held: switches adopted 0/7 -> 7/7 (production log
    2026-12-16..20: ~150-180 full re-reads were this).
  - SC144-4: anchor checkpoint after the system block: conversation switches 11 s -> 0.4-0.9 s first token; restore = cold read;
    not byte-identical to the previous build (chunk alignment, as Q6F-I1).
  - SC144-2: paced share works mechanically; speed under production pressure UNVERIFIED (trial).
- Production log baseline for the trial (96K, 2026-12-16..20): replies ~105 t/s without a job, ~77 at share 0.25, ~52 after the
  step to 0.5; 244 of 519 compactions reached the urgent mark; 815 prompts >8K re-read from scratch (40M tokens).

## Next

1. Review the trial after a day: re-reads (`-> fresh` with common >4K), adopt rate, urgent switches, reply speed by phase
   (`bench/serve/sc144_analyse.py` on the journal and engine.log).
2. Remaining re-reads: park the previous conversation instead of dropping it (another conversation or a tiny request evicts
   the whole state; needs a demote-to-paged path for a promoted foreground) and checkpoints inside background sessions.
3. Pace A/B under production pressure (interleaved), if the trial looks good.

## Previous state (2026-12-16)


## In production

- **2026-12-16 (owner-directed):** fetched `stratarustus` `origin/seamless` at `7a913778eb39`; backed up and updated production `terminal/serve/server.py` (SHA-256 `5d9d9e4e4b861403012a1ad76225bb736f43a2fa4aee865cddea669f11758c38`), `seamless.py` (SHA-256 `9a27e8b44300c8684903c6cec3f3752f675cb725bf6023989a4d02ca3fb8aebf`) and `seamless_memory.md` (SHA-256 `791dcd36fc8632edec3f36abb7ff90e300c4a74646e4b103086bd093677ec59f`). The `/v1/feed` hunk was skipped because the installed server has no such route; all other patch hunks applied. Backups: `serve/{server.py,seamless.py,seamless_memory.md}.bak-before-7a91377`. After confirming GPUs idle and no seamless job, restarted `rc2-96k` (healthy in ~38 s); `/health` reports `seamless_wait: true` and `seamless_oversize: true`.
- ChatUS `main` at `5a992c908851` (0.5.62) built with `cargo build --release --locked` and installed at `/usr/local/bin/chatus`; SHA-256 `36b8ad5b8cb8df96a593df12be864de10550eb5b934afbeda1abef7005dfcf63`; previous binary backup `/usr/local/bin/chatus.bak-before-5a992c9`. `defer_mcp = false` was absent from `~/.config/chatus/config.toml`; config TOML remains valid.
- SCM-1 task soak (prior deployment): 64/64 main requests; task recall 2/2; fact recall 2/2; other requests 8/8; 0 embedding failures; 2 seamless compactions, 0 failed. Details: `bench/runs/seamless-midtask-20261216/summary.json`.
- Rollback: restore the three `serve/*.bak-before-7a91377` files and restart `rc2-96k`; restore ChatUS from `/usr/local/bin/chatus.bak-before-5a992c9` if needed.


## ChatUS tool calls

- ChatUS 0.5.62 (`5a992c9`) can leave bare MCP tool names as text when the server has `alwaysLoadTools = true` in its MCP entry. The fully loaded tools are declared as `mcp_<server>_<tool>`, and ChatUS's bare-call recovery searches only deferred tools (`src/tools/bare_call.rs`). The production Strata journal reported undeclared names. Offline replay through the installed parser with mock schemas returned content for three bare names and three structured calls for their qualified names. The exact change that made the model start using shorter names is unconfirmed.

## Previous state (historical)

## In production

- **Engine binary updated 2026-12-13 12:10 (owner-approved): branch `p5k-s2` db3b305** in the q6-rc2 install (same unit, profiles, config). It is rtx6000-s2 (two data-race fixes, T022; prompt work T016–T020) with T014 / T015b on for all architectures. Against RC2 on the P5000: bitwise (draft hash eb830047, ids equal 8K–96K, server turns equal), prompt 32K 1183 → 1281 t/s (+8.3%), decode unchanged, +2 MiB VRAM. Ledger S2P-1..4, runs `bench/runs/s2p*`; rollback in docs/Q6_DEPLOYMENT.md. The Turing-only switches (T008, T009, T012, T013) gave nothing on Pascal (S2P-3, S2P-4) and stay sm_70+.
- **q6-rc2 serves :8080 and embeddings on :8095 since 2026-12-13** (owner-approved cutover). Tag `q6-rc2` (engine source rc2-gen d7a9eb0); `main` = rc2-gen. Deployment, profiles and rollback: [docs/Q6_DEPLOYMENT.md](docs/Q6_DEPLOYMENT.md).
  - `llama-ctl` choices: **`rc2-96k`** (default; 98,304 context, KV fully resident), `rc2-112k` and `rc2-128k` (KV auto: paged during the prompt, promoted to resident when it fits). Units `strata-rc2@<ctx>.service`.
  - Embeddings: `bge-small-en-v1.5` inside the engine (EM6), the API llama-chat already uses; vectors match llama-chat's stored ones (cos 0.9998).
  - Measured on production at 96K with a 94K prompt: TTFT 83 s, decode 91–96 t/s; follow-up turn 0.3 s from the checkpoint; embeddings p50 10.7 ms during that prompt, 2.2 ms idle.
- **What RC2 brought ([docs/Q6_RC2_PROPOSAL.md](docs/Q6_RC2_PROPOSAL.md), [docs/Q6_GENERATION_RESEARCH.md](docs/Q6_GENERATION_RESEARCH.md)):** MTP decode +12% to +17% over q6-rc1 at 8K / 32K / 128K, greedy +1.3% to +1.7%, sampled MTP +11% to +15%; prefill unchanged. Output ids identical to RC1. Every change has a run-time switch.
- **RC2 qualification (shortened to about 1 h by the owner):** CUDA, workspace and ISA gates; sweep 8K / 32K / 128K plus 128K at the 262K ceiling; API smoke 18/18; agent tests 6/6 greedy and sampled; robustness resident and paged + promotion; checkpoint == cold (also with forced demotion). Not run: the 2 h soak (production testing instead), the full 512–252K sweep on the final build.

## Engine and earlier campaigns (Q6F, Q6R, RC1)

- **Engine.** Q6 (UD-Q6_K_XL) on both P5000s, every layer split over the two cards (H2), all weights resident.
  - Context to 262,144: f16 KV, host-backed paged KV past 64K, promoted to resident after the prompt when it fits (to about 128K), sized to occupancy so the 256K ceiling costs no decode speed (C10).
  - MTP drafter is the default decode path (exact greedy).
  - Embedding service for llama-chat runs inside `strata-wm --serve` on 127.0.0.1:8095.
  - Reports: [docs/CONTEXT_256K.md](docs/CONTEXT_256K.md) (previous campaign), [docs/Q6_FINAL_OPTIMISATION.md](docs/Q6_FINAL_OPTIMISATION.md) (this campaign) and [docs/Q6_PRODUCTION_QUALIFICATION.md](docs/Q6_PRODUCTION_QUALIFICATION.md) (release gates).
- **Baseline at 364f0bc** (`bench/runs/q6f-base-364f0bc`, source-code needle fixtures, 400 new tokens):
  - prefill 1,012 t/s at 2K, 1,040 at 8K–32K, 1,003 at 64K, 981 at 96K and 957 at 128K;
  - plain greedy decode 69.7 t/s at 8K and 66.3 at 128K;
  - MTP decode varies with the text: 77–113 t/s.
- **Final, main 7fd1479** (`bench/runs/q6r-final-7fd1479`, same method):
  - prefill 1,113 t/s at 2K, 1,173–1,187 at 8K–48K, 1,142 at 64K, 1,110 at 96K, 1,079 at 128K, 1,019 at 192K and 967 at 252K: +11% to +16% at every size, bitwise;
  - decode unchanged (greedy 69.7 at 8K, 66.2 at 128K);
  - MTP and greedy id streams identical at every size.
- **New this campaign:**
  - **Pascal operand-delivery research (Q6R, [docs/Q6R_PASCAL_RESEARCH.md](docs/Q6R_PASCAL_RESEARCH.md)).**
    - The routed-expert GEMM's activation tile was a 2-way shared-memory bank conflict; the tile is now transposed.
    - gate_up is register-pipelined and down is expert-major; dense projections use 8 rows per thread.
    - All bitwise: production logits are byte-identical to the previous main (e06c1c6).
    - Routed-expert time −32% and 64K prefill +14%.
    - Rejected, with measurements: SHFL register caches, `__ldg` bypass, per-bucket dispatch, CTA sizes 128 and 512.
  - **Prompt-end checkpoints (Q6F-I1).** A chat turn that rewrites the previous assistant message no longer re-reads the conversation: at 98K, TTFT drops from 101 s to 0.43 s, with ids identical to a cold run.
  - **Serve robustness suite (`bench/serve/robust_test.py`).** It covers tiny prompts, STOP/resume, shorter or changed suffixes, checkpoint restore, STOP during decode and seeded sampling.
  - **Kernel study tools (`bench/kern/`).**
  - **Occupancy-sized KV promotion with growth and demotion (C10/C10b).** At the 256K ceiling, 128K decode is 66.2 greedy / 68.6 MTP t/s (was 58.3 / 62.1), 96K 67.3 / 77.0 (was 62.3 / 71.4); ids unchanged.
  - **MTP chain cut 0.5 → 0.8 (D2).** +4.3% geomean decode over 8 chat workloads, exact.
  - **Release candidate `q6-rc1` = main after the Q6R merge; qualified on the final build.**
    - Gates: [docs/Q6_PRODUCTION_QUALIFICATION.md](docs/Q6_PRODUCTION_QUALIFICATION.md).
    - API smoke 19/19 at the 256K ceiling; agent tool-use tasks 12/12, greedy and sampled.
    - Robustness S1–S6 pass, resident and paged + promotion.
    - 2 h staging soak: 873 requests, 0 errors, no restart; 3589 embeddings, 0 failures.
    - CUDA, workspace and ISA gates pass. KL vs exact mode to 128K is unchanged: logits byte-identical to the RC.
    - Deployment and rollback: [docs/Q6_DEPLOYMENT.md](docs/Q6_DEPLOYMENT.md).

- **Vision (V1, branch `vision`, [docs/VISION.md](docs/VISION.md)).** Pictures through upstream's own path: the frontend and `strata-vision` (CUDA, mmproj-BF16) unchanged, `GENI` + M-RoPE + picture rows in the engine.
  - Text bitwise unchanged (475 protocol lines vs 0da87d9); acceptance 10/10; MTP on = off; 7/10 token-identical to upstream's engine on the same GENI lines, the rest same content.
  - ikuri's MCP `vision_frame` returns the webcam frame as a picture and chatus forwards tool pictures, so the model looks when it wants.

## x2 activations for production (2026-12-13, branch `x2-prod`; EXPERIMENTS X2P-1..4)

- **Production runs int8** (`WM_ACT` unset); x2 is an opt-in, not deployed.
- **RC2 as built:** x2 prompts take 6.2x as long as int8 (window path), decode -5.8% (8K) / -8.2% (32K). 78% of the prompt gap is the window path, 22% the x2 arithmetic (X2P-1).
- **Built on `x2-prod` (default int8 byte-identical to RC2 at 8K):** chunked prefill under x2 (X2P-3) and the shared / split draft head under x2 (X2P-2). x2 prompts 2.34x int8 at 8K and 32K; decode -2.6% (8K), +2.0% (32K, outputs differ). KL vs exact 4.3e-3 (8K) / 8.7e-3 (32K) vs int8 1.31e-2 / 2.22e-2.
- **Remaining prompt cost:** the GatedResidual in 8-row window batches is 58% of it (X2P-3d). Next: two-plane GatedResidual chunk kernels (est. ~1.5x int8), then a fused two-plane dense GEMM (Q6F-B3).
- **x2 on one weight family only does not help** (X2P-4, `WM_X2_ONLY`): the gain needs every family. Leave-one-out untested.

## P5000 activation precision (2026-12-14, branch `p5k-prec`; EXPERIMENTS PP-0..PP-17; docs/P5000_ACTIVATION_PRECISION.md, docs/ERROR_LOCALISATION.md)

- **Production runs the split-mode trial since 2026-12-14 22:48** (owner-directed, overnight): engine 7e7cbdc with `WM_ACT=x2f WM_ACT_PREFILL=x2` in all three rc2 profiles, profile rc2-96k. Installed without the deployment qualification; rollback and smoke results in docs/Q6_DEPLOYMENT.md.
- **To do (in order)**: (1) review the trial: `serve/logs/engine.log` errors, VRAM, owner feedback; (2) with production off, `bench/prec/ppdeploy.sh` (int8 bytes vs production, x2f / split bytes vs prec11, window-test) for the installed binary; (3) PP-18 rerun `bench/prec/pp18.sh` + `pp18sum.py` (split vs x2f MTP acceptance, 20 prompts; interrupted after 15 int8 runs); (4) a 10-20K-token held-out NLL set; (5) Q4 weights with docs/ERROR_LOCALISATION.md; (6) rc2-112k / rc2-128k with split not yet started in production.
- **Recommendations**: Fast int8 (default); Balanced `WM_ACT=x2f` (90% prefill, 98% greedy, 95-102% MTP, now with PP-11's bitwise DP2A prompt GEMM); Quality `WM_ACT=x2f WM_ACT_PREFILL=x2` (PP-15: KL -24% vs x2f, CI -34..-13%; 88% prefill; greedy = x2f; MTP parity unresolved: acceptance differs at 8K / 96K on 2-4 runs). Same switches at 128K (112K prompt resident with MTP, 16.1 GB peak per card).
- **Where the error lives** (PP-12..17): free-running KL is ~94% route-flip cascade; with the reference's routes forced Q6 is 1.34e-3 from Q8, int8 activations add +92%, x2f +0.0%. The Q6 weight error is spread over depth and tensors (routed downs: 5% of it at 5x the budget; layer-22 sink fix: no effect). No mode differs measurably on NLL (+-0.01 nats/token) or tasks. Method for Q4: docs/ERROR_LOCALISATION.md.
- **Rejected**: KV / QSA f32 (PP-13), routed-down donors within budget (PP-14), layer-22 refit (PP-16). Tools stay opt-in.
- **Next**: a 10-20K-token held-out NLL set; per-family weight attribution under replay if a higher-precision weight variant is wanted; MTP acceptance under split on more prompts.

## Prompt-speed switches (2026-12-15, branch `p5k-speed`; EXPERIMENTS PS-1 / 2 / 4 / 5 / 7)

- **Next on the P5000: [docs/prompts/p5000-speed.md](docs/prompts/p5000-speed.md)**, step by step for any agent; one driver, `bench/prec/ps.sh build | kernels | engine | report`. Needs both cards for about 45 minutes (owner's OK).
- New prompt kernels, all off by default and bitwise equal to today's in int8, x2f, x2 and split (L0 on an RTX 6000, sm_61 build): `WM_GR_UPC=8`, `WM_MMQ_DUAL=8`, `WM_MOE_DP2=1`; `WM_PS=1` = all three. Estimate for split: about +10% prompt speed, **unverified**: no speed was measured on a P5000, and the whole engine has not run with the switches yet (`ps.sh engine` does both).
- Everything else, Pascal and RTX apart: [docs/SPEED_BACKLOG.md](docs/SPEED_BACKLOG.md).
- **Loop check (PP-19 / PP-20):** the owner's thinking loop replayed after a coding-agent prompt. With exact arithmetic (CPU reference,
  stock Q6) the model leaves it in the first sentences, but from about the tenth sentence on `</think>` falls below top-p 0.95's cut and
  the loop cannot end (`bench/runs/pp19-loop-20261215`). Whether int8 or split tilts those first sentences is PP-20: step 5 of the
  P5000 prompt (`ps.sh loops`); on the RTX box it needs an owner window. One-card control, int8: UNCLEAR (exit log-odds -0.135,
  CI -0.217..-0.055; never leaving by sentence 10: 0.24% -> 0.35%), not production's path.

## Open owner items

- **Restart `train-driver.service`** (its queue was empty at cutover). Until then the driver keeps its old copy of `trainctl`: a training job that needs RC2's VRAM waits instead of evicting RC2.
- **rc2-112k and rc2-128k have not run in production yet** (installed; the mode is the one qualified at those sizes). Check each with a long prompt when the GPUs are free.
- **Rollback has no embeddings.** `llama-ctl use qwen4-q6-2x` restores the previous upstream profile, but `llama-embed.service` is masked (since 2026-12-11), so :8095 would be silent unless it is unmasked.

## Blockers

- GPU development needs both cards, which production now holds. Experiments need the owner to switch the LLM off (`llama-ctl use off`) or a window agreed with them; staging (`tools/serve.sh`) refuses to start while a profile is active.
