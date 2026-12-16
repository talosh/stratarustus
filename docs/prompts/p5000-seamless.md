# Task: compile and test the `seamless` branch on the two P5000 cards

You are on the machine with two Quadro P5000 cards. The branch `seamless` adds three things to the engine:

- **Background compaction:** a second, background session on the same model can summarise an old conversation and rebuild it while the foreground keeps answering.
- **Lenient draft acceptance:** an option that makes sampled replies faster by keeping more of the drafter's guesses.
- **Fused expert block:** a kernel that is tested here, but not used for decoding.

All of it was written and measured on another machine with different cards. Your job: compile it here, run the tests, and report the results. A script does the work. You run its commands in order and copy its report.

## Where the code is

| | |
|---|---|
| Repository | https://github.com/talosh/stratarustus (the remote `origin` of the checkout on this machine) |
| Branch | `seamless` |
| Commit | the newest one |

Step 1 puts it into a new folder. The existing checkout stays as it is.

## How to work

- Do the steps in order. Copy each command exactly. Replace only `FOLDER` (you get it in step 1) and `PROFILE` (step 3).
- Each run of `sc.sh` ends with a line that starts with `NEXT:`. **Do what that line says.**
- Steps 2 and 4 to 8 take longer than a normal command may. Start them in the background (Bash tool: `run_in_background: true`), wait for the message that they ended, then read the end of their output. Do not start the next step before the previous one has ended.
- `NEXT: STOP`, or anything this page does not describe: go to "If something goes wrong" below.
- Steps 4 to 6 write a live log for every check and print its path (`(live log: ....progress)`). While you wait,
  you may read the end of the newest one (`tail -20 <path>`) to see what the engine is doing. Do not act on it: the
  script handles stalls itself (after 5 minutes without engine output it saves a diagnosis next to the log, stops
  that test engine, marks the check failed and goes on).
- A step that prints failures keeps running and ends with its `NEXT:` line. Wait for that line. Do not switch
  production back on while a step is still running.
- Step 4 prints a line `USE: SC_ENV="..."`. Write it down: it is `SETTING`. Steps 5 to 8 and 10 start with it.

## Do not

- Do not switch production off before the owner says yes (step 3).
- Do not change clocks, power limits, fans, drivers, services or kernel settings.
- Do not edit any file. The script writes the results.
- Do not install the new program in production.
- Do not draw conclusions or recommend anything: the owner and the developers decide from the report.

## Step 1: get the code (1 minute)

Run this inside the existing checkout of the repository:

```bash
cd "$(git rev-parse --show-toplevel)" && git fetch origin && (git worktree add ../stratarustus-seamless -b seamless origin/seamless 2>/dev/null || true); cd ../stratarustus-seamless && git checkout -q seamless && git pull -q --ff-only && pwd && test -x bench/p5k/sc.sh && echo CODE OK
```

The last two lines must be a path and `CODE OK`. The path is `FOLDER` in all commands below: write it down.

No `CODE OK`: stop and tell the owner.

## Step 2: build (about 25 minutes; production stays on)

```bash
FOLDER/bench/p5k/sc.sh build
```

This compiles the engine, a reference engine (the commit the branch starts from) and the tests, and makes the test inputs.

## Step 3: ask the owner to free the cards

```bash
llama-ctl status; trainctl status; nvidia-smi
```

1. Write down the active profile, for example `rc2-112k`. This is `PROFILE`.
2. If a training job is running or waiting: stop and tell the owner.
3. Ask the owner this, and **wait for the answer**:

> May I switch the LLM off for about 3 hours (4 at most) to test the seamless branch: memory probe, checks, memory, speed with lenient acceptance, and compaction end to end? The embeddings on :8095 stop too. I will switch PROFILE back on afterwards. If 3 hours is too long, I can stop after the checks (about 40 minutes).

Only after a "yes":

```bash
sudo llama-ctl use off
```

No "yes": stop here. If the owner allows only the short version, do steps 4 and 5, then go to step 9.

## Step 4: what a background session costs on these cards (about 8 minutes)

```bash
FOLDER/bench/p5k/sc.sh memprobe
```

It ends with `USE: SC_ENV="..."` (write it down: `SETTING`, for example `SC_ENV="WM_BG_MIN_FREE_MB=1248 WM_BG_MTP=0"`) or with
`USE: none`. With `USE: none` its `NEXT:` line sends you to step 9.

## Step 5: checks (about 30 minutes)

```bash
SETTING FOLDER/bench/p5k/sc.sh check
```

`SETTING` is the whole text from step 4, for example `SC_ENV="WM_BG_MIN_FREE_MB=1248 WM_BG_MTP=0" FOLDER/bench/p5k/sc.sh check`.
The kernel tests, the same output as the reference engine, background sessions, and fault injection.

## Step 6: memory and slice settings (about 25 minutes)

```bash
SETTING FOLDER/bench/p5k/sc.sh memory
```

## Step 7: speed and answer quality with lenient acceptance (about 60 minutes, up to 2 hours)

```bash
SETTING FOLDER/bench/p5k/sc.sh speed
```

## Step 8: compaction end to end (about 60 minutes, up to 3 hours)

```bash
SETTING FOLDER/bench/p5k/sc.sh e2e
```

## Step 9: switch production back on

Always do this if you switched it off, also after a `STOP`:

```bash
sudo llama-ctl use PROFILE; llama-ctl status
```

The status must show `PROFILE` as active and the server on `:8080` as OK. If not, tell the owner at once.

## Step 10: save the results

```bash
SETTING FOLDER/bench/p5k/sc.sh report
```

(Without a `SETTING` from step 4, leave it out.) If it ends with `NEXT: commit and push`:

```bash
cd FOLDER && git add -f bench/runs/sc/REPORT.md bench/runs/sc/results && git status --short
```

The list may contain only files under `bench/runs/sc/`. Anything else: stop and tell the owner. Otherwise:

```bash
cd FOLDER && git commit -m "P5000 results of the seamless branch (bench/p5k/sc.sh)" && git push origin seamless && git log --oneline -1
```

If the push is refused because the branch moved on: `git pull --rebase origin seamless && git push origin seamless`. If that fails too, stop and tell the owner (the commit stays on this machine).

## Step 11: tell the owner

Copy the text that step 10 printed between `copy from here` and `to here` into your answer, without changes. Add the commit from the last command. Do not add numbers or conclusions of your own.

## If something goes wrong

1. Is production switched off? Do step 9 first.
2. Did step 4 or 5 start? Do step 10: the report also covers failures.
3. Tell the owner which step it was, and the last 20 lines of its output. If the output names a stall diagnosis
   (`....stall.txt`), add its first 40 lines.

Do not repeat the step and do not try to repair it.

---

## Background (not needed for the steps)

Details: `docs/P5000_TEST_PLAN.md` (what is tested and why) and `docs/SEAMLESS_COMPACTION.md` (the design and the results so far).

| Step | What it answers | Result on the RTX 6000 machine |
|---|---|---|
| memprobe | How much card memory does one background session take, with and without its drafter state, and which setting fits? | about 1,050 MiB per card; 24 GB cards have room |
| check | Does everything run and give the right answers on Pascal? Does the default engine give exactly the same tokens as the reference? | everything passes |
| memory | How much card memory does a background session take on 16 GB cards, and how much does it slow the foreground? | foreground kept 74 to 75% of its speed during a background read; longest pause 50 ms with window slices |
| speed | How much faster are sampled replies with lenient acceptance (lambda 1, 0.5, 0.3; draft depth 3 to 5), and do answers get worse? | lambda 0.3: +8.7% with no measurable loss; production there uses it |
| e2e | A 40-turn conversation, fast tool output and thinking, with no compaction, with compaction that stops the conversation, and with background compaction | background compaction: 72% speed while it runs, first word after a switch as fast as a normal turn, all 6 early facts recalled; fast tool output still falls back to stopping |
