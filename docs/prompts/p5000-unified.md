# Task: put the unified engine and the Rust server into production on the two P5000 cards

You are on the machine with two Quadro P5000 cards. Both machines now run the same code: one engine that picks the kernels for the card it finds, and a server written
in Rust instead of `serve/server.py`. It runs in production on the RTX 6000 machine. Your job: build it here, check that the engine gives the same tokens as the one in
production, install it, check it, and report. A script does the work. You run its commands in order.

## Where the code is

| | |
|---|---|
| Repository | https://github.com/talosh/stratarustus (the remote `origin` of the checkout on this machine) |
| Branch | `seamless` |
| Commit | the newest one |
| Production here | `/home/agent/stratarustus-q6-rc2`, profile `rc2-144k` |

## How to work

- Do the steps in order. Copy each command exactly. Replace only `FOLDER` (step 1).
- Each run of `unified.sh` ends with a line that starts with `NEXT:`. **Do what that line says.** `NEXT: STOP`, or anything this page does not describe: go to "If something goes wrong".
- Step 2 and step 4 may take longer than a normal command may. Start them in the background (Bash tool: `run_in_background: true`) and wait for the message that they ended.

## Do not

- Do not switch production off or install anything before the owner says yes (step 3).
- Do not change clocks, power limits, fans, drivers, unit files, profiles or kernel settings.
- Do not edit any file. Do not print the API key.
- Do not repair a failed step yourself.

## Step 1: get the code (1 minute)

Run this inside the existing checkout of the repository:

```bash
cd "$(git rev-parse --show-toplevel)" && git fetch origin && (git worktree add ../stratarustus-seamless -b seamless origin/seamless 2>/dev/null || true); cd ../stratarustus-seamless && git checkout -q seamless && git pull -q --ff-only && pwd && test -x bench/p5k/unified.sh && echo CODE OK
```

The last two lines must be a path and `CODE OK`. The path is `FOLDER` below.

## Step 2: build (production stays on)

```bash
FOLDER/bench/p5k/unified.sh build
```

It builds the engine and the server, runs the server's tests, checks for forbidden CPU instructions, and reads the production config with the new server without starting it.
If it says that the server refuses the config, stop and give the owner that line.

## Step 3: ask the owner

```bash
llama-ctl status; trainctl status; nvidia-smi
```

If a training job is running or waiting: stop and tell the owner. Otherwise ask this, and **wait for the answer**:

> May I switch the LLM off to compare the new engine with the production one, and, if they give the same tokens, install the new engine and the Rust server as rc2-144k and start it? The embeddings on :8095 stop too while it is off. If a check fails I put the old files back and start the old version.

Only after a "yes":

```bash
sudo llama-ctl use off
```

## Step 4: compare the engines

```bash
FOLDER/bench/p5k/unified.sh engine
```

It sends the same requests to the production engine and to the new one, with production's own settings. Every token must be the same.
If it fails, switch production back on (`sudo llama-ctl use rc2-144k`; nothing was installed yet), then do step 7.

## Step 5: install and start

```bash
FOLDER/bench/p5k/unified.sh install
```

```bash
sudo llama-ctl use rc2-144k
```

## Step 6: check

```bash
FOLDER/bench/p5k/unified.sh verify
```

If a line starts with `FAIL`, its `NEXT:` line puts the old version back. Do exactly that:

```bash
FOLDER/bench/p5k/unified.sh rollback
```

```bash
sudo llama-ctl use rc2-144k
```

Then `llama-ctl status` must show `rc2-144k` active and `:8080` OK. If not, tell the owner at once.

## Step 7: save the results

```bash
FOLDER/bench/p5k/unified.sh report
```

```bash
cd FOLDER && git add -f bench/runs/unified-p5k/results.txt && git status --short
```

The list may contain only `bench/runs/unified-p5k/results.txt`. Anything else: stop and tell the owner. Otherwise:

```bash
cd FOLDER && git commit -m "P5000: unified engine and Rust server (bench/p5k/unified.sh)" && git push origin seamless && git log --oneline -1
```

If the push is refused because the branch moved on: `git pull --rebase origin seamless && git push origin seamless`.

## Step 8: tell the owner

Copy the text between `copy from here` and `to here` into your answer, without changes, and add the commit. Tell the owner to try one real chat in chatus.
Going back later, at any time: `FOLDER/bench/p5k/unified.sh rollback`, then `sudo llama-ctl use rc2-144k`. To go back to the Python server only, with the new engine:
`STRATA_PROD=/home/agent/stratarustus-q6-rc2 FOLDER/tools/serve/cutover.sh disable`, then `sudo llama-ctl use rc2-144k`.

## If something goes wrong

1. Is production switched off? If step 5 was started, run the rollback of step 6. In any case `sudo llama-ctl use rc2-144k`.
2. Do step 7.
3. Tell the owner which step it was and the last 20 lines of its output.
