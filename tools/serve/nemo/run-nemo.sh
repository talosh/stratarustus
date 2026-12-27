#!/bin/sh
# NemoChonk Nano 95B-A7B UD-Q8_K_XL on both RTX 5000s (llama-ctl profile nemo, unit strata-nemo.service): strata-api + strata-wm on $1 (default 8080), embeddings :8095.
# The API key is read from /etc/agentctl/bonsai.env, as run-rc2.sh does.
set -eu
P=/home/agent/stratarustus-nemo; V=$P/terminal/serve
# Nemo's own balance (UR5K-13 to 16, 2026-12-26). Qwen4 keeps its settings in stratarustus-q6-rc2/run-rc2.sh; nothing here applies to it.
# DROP_RATIO=2: an old thought with more than twice its length behind it stays until a compaction. Dropping it has all that read again before the next
# reply: at 10 a third of all reading, 1.1 s a request (UR5K-25); the conversation grows 10 % faster at 2
# ORPHAN_S=60: the job of a conversation left alone makes room for another one's after a minute (300 s: an old conversation held it for ten)
export STRATA_SEAMLESS_PREWARM=1 STRATA_SEAMLESS_DROP_RATIO=2 STRATA_SEAMLESS_ORPHAN_S=60 STRATA_SEAMLESS_RETAIN=12288
# When: a compaction starts at 124K of 192K (116K until UR5K-41 made it shorter) and has 52K tokens of room before a request waits for it (HOLD); from URGENT on the new
# conversation is still read beside the replies (FINISH; else the next request reads the rest itself: 40, 20, 48 and 24 s on 2026-12-26, UR5K-29)
export STRATA_SEAMLESS_START=126976 STRATA_SEAMLESS_URGENT=167936 STRATA_SEAMLESS_HOLD=0.91 STRATA_SEAMLESS_FINISH=1
# How fast: what is left is counted by phase with Nemo's rates in tokens per second of the engine's time (engine 88605cb55c57 behind 110K tokens: writing 130,
# reading a piece of 4,096 in 1.5-1.7 s, of 2,048 in 1.1, of 1,024 in 0.8-1.1; UR5K-39); a job's own writing rate replaces the first once it is known.
# The background has at least 45 % of a reply's time: with 25 a burst of reading (33K tokens in 45 s) overtook the job (`bench/serve/seam_schedule.py`, UR5K-30)
export STRATA_SEAMLESS_PACE=1 STRATA_SEAMLESS_PACE_MIN=0.65 STRATA_SEAMLESS_PACE_MAX=0.75 STRATA_SEAMLESS_PACE_PHASES=1 STRATA_SEAMLESS_GEN_TPS=110 STRATA_SEAMLESS_PF_TPS=2600
# What: the first memory is written whole (prompt v2), later ones by their changes (EDIT); no tidying pass then. MEMORY=8192: up to 12,288 tokens; with half
# of it the model had to cut a third of the memory at once and dropped facts and decisions (UR5K-15). LIVE=1 would ask for the changes in the conversation the engine
# holds, so that only the question is read (5K-16K tokens, not 37K-57K): off, on the cards the model then wrote 5-7 new entries where it writes 18-39 from records (UR5K-26)
# LESSONS=80: decisions and hypotheses that the model drops again and again stay while the memory is less than 80 % full (UR5K-42: 27 instead of 9 after 22 updates)
# NOTICES: how messages begin that chatus sends in the user's role by itself (981 of 993 in one chat); none of them is a standing instruction (UR5K-33)
export STRATA_SEAMLESS_MEMORY=8192 STRATA_SEAMLESS_PROMPT_FILE=$V/seamless_memory_v2.md STRATA_SEAMLESS_EDIT=1 STRATA_SEAMLESS_LIVE=0 STRATA_SEAMLESS_LEAVE_OUT=memory STRATA_SEAMLESS_NOTICES="[Event,[Scheduled message,[Continuous operation" STRATA_SEAMLESS_MASK=1500 STRATA_SEAMLESS_MASK_KEEP=3 STRATA_SEAMLESS_PIN=1 STRATA_SEAMLESS_CURATE_EVERY=0 STRATA_SEAMLESS_LESSONS=80
# The background reads its prompts in chunks between the foreground's tokens, not in windows of 8 tokens. Reading is three quarters of a compaction's engine time, and a chunk
# copies the experts it lacks once: the longer, the cheaper (UR5K-41); a request or the end of the reply makes the engine drop one within a tenth of a second
export WM_BG_WIN_ROWS=0 WM_BG_CHUNK=16384
key=$(awk -F= '$1=="CODER_API_KEY"{print $2; exit}' /etc/agentctl/bonsai.env)
[ -n "$key" ] || { echo "run-nemo: no CODER_API_KEY in /etc/agentctl/bonsai.env" >&2; exit 1; }
export STRATA_API_KEY="$key" HOME="$P/serve/home" XDG_CONFIG_HOME="$P/serve/home/.config" CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_API_PYTHON=/home/agent/strata-0229/terminal/.venv/bin/python
cd "$P/terminal"
exec "$P/bin/strata-api" --config "$P/serve/nemo-192k.json" --port "${1:-8080}"
