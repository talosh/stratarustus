# Task: test the prompt-speed switches on the two P5000 cards, and run the loop check

You are on the machine with two Quadro P5000 cards. Three new GPU kernels should make reading a prompt faster. They are finished, and they give the same output as today's kernels, bit for bit. Nobody has measured their speed on a P5000 yet: that is your task. While the cards are free you also run one check of the existing modes (step 5). One script, `bench/prec/ps.sh`, does the work. You do not need to write, change or understand any code.

## Where the code is

| | |
|---|---|
| Repository | https://github.com/talosh/stratarustus (the remote `origin` of the checkout on this machine) |
| Branch | `p5k-speed` |
| Commit | `LOOPCOMMIT` or later |

Step 1 puts it into a new folder. The existing checkout stays as it is.

## How to work

- Do the steps in order. Copy each command exactly. Replace only `FOLDER` (you get it in step 1) and `PROFILE` (step 3).
- Each run of `ps.sh` ends with a line that starts with `NEXT:`. **Do what that line says.**
- Steps 2, 4, 5 and 6 take longer than a normal command may. Start them in the background (Bash tool: `run_in_background: true`), wait for the message that they ended, then read the end of their output. Do not start one twice.
- `NEXT: STOP`, or anything this page does not describe: go to "If something goes wrong" below.

## Do not

- Do not switch production off before the owner says yes (step 3).
- Do not change clocks, power limits, fans, drivers, services or kernel settings.
- Do not edit any file. The script writes the results.
- Do not install the new program in production.
- Do not work on `docs/SPEED_BACKLOG.md`. Those are other tasks.

## Step 1: get the code (1 minute)

Run this inside the existing checkout of the repository:

```bash
cd "$(git rev-parse --show-toplevel)" && git fetch origin && git worktree add ../stratarustus-p5k-speed -b p5k-speed origin/p5k-speed; cd ../stratarustus-p5k-speed && git pull --ff-only && pwd && git merge-base --is-ancestor LOOPCOMMIT HEAD && echo CODE OK
```

The last two lines must be a path and `CODE OK`. The path is `FOLDER` in all commands below: write it down.

No `CODE OK`: stop and tell the owner.

## Step 2: build (about 15 minutes; production stays on)

```bash
FOLDER/bench/prec/ps.sh build
```

## Step 3: ask the owner to free the cards

```bash
llama-ctl status; trainctl status; nvidia-smi
```

1. Write down the active profile, for example `rc2-96k`. This is `PROFILE`.
2. If a training job is running or waiting: stop and tell the owner.
3. Ask the owner this, and **wait for the answer**:

> May I switch the LLM off for about 75 minutes (2 hours at most) to test the prompt-speed switches and run the loop check? The embeddings on :8095 stop too. I will switch PROFILE back on afterwards.

Only after a "yes":

```bash
sudo llama-ctl use off
```

No "yes": stop here.

## Step 4: test the kernels alone (about 5 minutes)

```bash
FOLDER/bench/prec/ps.sh kernels
```

## Step 5: the loop check (about 25 minutes, up to 45)

```bash
FOLDER/bench/prec/ps.sh loops
```

## Step 6: test the whole engine (about 35 minutes, up to 75)

```bash
FOLDER/bench/prec/ps.sh engine
```

Leave this step out if step 5 said so.

## Step 7: switch production back on

Always do this if you switched it off, also after a `STOP`:

```bash
sudo llama-ctl use PROFILE; llama-ctl status
```

The status must show `PROFILE` as active and the server on `:8080` as OK. If not, tell the owner at once.

## Step 8: save the results

```bash
FOLDER/bench/prec/ps.sh report
```

If it ends with `NEXT: commit and push`:

```bash
cd FOLDER && git add EXPERIMENTS.md bench/runs/ps && git status --short
```

The list may contain only `EXPERIMENTS.md` and files under `bench/runs/ps/`. Anything else: stop and tell the owner. Otherwise:

```bash
cd FOLDER && git commit -m "PS-1/2/4/5, PP-20: P5000 results (bench/prec/ps.sh)" && git push origin p5k-speed && git log --oneline -1
```

## Step 9: tell the owner

Copy the text that step 8 printed between `copy from here` and `to here` into your answer, without changes. Add the commit from the last command. Do not add numbers or conclusions of your own.

## If something goes wrong

1. Is production switched off? Do step 7 first.
2. Did step 4 finish? Do step 8: the report also covers failures.
3. Tell the owner which step it was, and the last 20 lines of its output.

Do not repeat the step and do not try to repair it.

---

## Background (not needed for the steps)

| Switch | What it does | Expected prompt speed on the P5000, split mode |
|---|---|---|
| `WM_GR_UPC=8` | joins two kernels that pass 32 KB per token through GPU memory | +4.5 to +5.8%. The surest winner |
| `WM_MMQ_DUAL=8` | matrix multiply with fewer shared-memory reads and better stores | about +4% |
| `WM_MOE_DP2=1` | fewer instructions in the expert kernels | 0 to +3% |
| `WM_PS=1` | all three | about +10% |

These are estimates from instruction counts and an older P5000 profile, not measurements. Decode speed does not change. `ps.sh kernels` finds the winners and `ps.sh engine` tests them together, in split mode and in int8, with the switches off and on in turn.

What `KEEP` means: the output is unchanged byte for byte, every run with the switches is faster than every run without them, and the median gain is above 1%. Both must hold for an 8K prompt and for a 32K prompt in the 96K production context.

The loop check (EXPERIMENTS.md PP-20): the owner saw the model's thinking stuck in a loop ("Let me write the file. / Now. / Producing. / ..."). `ps.sh loops` replays that loop as fixed text after a coding agent's prompt (1K, 8K and 32K tokens) and measures, in int8 and split against the exact setting, the model's chance of ending its thinking at each sentence end. `NO TILT` means our arithmetic leaves those odds as exact arithmetic has them; `TILTS TOWARD LOOPING` means it lowers them.

For the owner, to use a winner: run an engine built from this branch and add the switches to `env` in the profile's `serve/strata-rc2-<ctx>.json` (docs/Q6_DEPLOYMENT.md). Remove them to go back.
