# NemoChonk on two Quadro P5000 (since 2026-12-28)

For whoever works on the engine next. The machine in service lost its two RTX 5000s to power cuts; two P5000s (GP104, sm_61, 16 GB, no tensor cores) are back in it. Ledger: UR5K-48 to UR5K-70.
Branch `nemo-p5000` (on top of `nemo-engine` ad96faf). It was not built or run for RTX cards after UR5K-68: build and test there before merging.
Build for these cards alone: `WM_CUDA_ARCH=sm_61`, CUDA 12.9. Tools: `bench/nemochonk/p5000/`.

## Where it stands

| | First engine that ran (c7a5212 for sm_61) | Now | Now, inputs of 8 bits (option) |
|---|---|---|---|
| Reading 16K behind 8K, t/s | 160 (windows of 16) | 1,428 | 1,952 |
| Reading 16K behind 100K | 153 (at 32K) | 1,350 | 1,803 |
| Adding 500 tokens at 89K | | 696 | 816 |
| Reply alone, a step at two drafts, 17K deep beside other programs | 28 to 32 ms | 21.6 ms | the same |

The two columns on the right: in turn within one load, two or three each, spread 1 % (500 tokens: 4 to 10 %). The first column: other runs, same texts.

## What is different without tensor cores (`k::soft()`)

All of it is the default there and off on RTX cards; `WM_NEMO_SOFT=1` takes the kernels on Turing too (tests only).

- **Products in integers** (`soft8.cuh`, `soft4.cuh`): DP2A, 16-bit inputs by 8-bit weights or 4-bit codes turned into bytes. Sums start at 1.5 * 2^23, so they become f32 without a conversion.
- **What is exchanged:** results, not inputs (`WM_NEMO_HALVES`, `WM_NEMO_TWICE` off): the cards are slower at multiplying than the way through the host is.
- **Attention of a chunk by rows** (UR5K-68): each card takes half of the rows with all 16 heads, so it chooses positions for half of them and reads the chosen keys and values once. `WM_NEMO_WIDE=0`: by heads.
  *Could be worth a try on RTX cards without a link.*
- **Choice of positions** (`soft_pick.cuh`, UR5K-66): 8-bit scores say which keys are sure, only those near the K-th best are scored exactly. The same choice, a third of the time. *Not tied to these cards either.*
- **An expert's second matrix** only by the inner values that are not zero (`soft_few.cuh`, UR5K-61), one in six.
- **Replies:** positions and values read once for all rows and heads (`soft_seen.cuh`); weights asked for before the inputs are ready (`soft1.cuh`).
- **For every card:** the thread that waits for windows is a deadline thread (`WM_FRONT=0`: not), UR5K-60: 28.0 -> 21.6 ms a step beside other programs. Needs `AmbientCapabilities=CAP_SYS_NICE`.

## Switches

- `WM_NEMO_BYTES=1|2|3`: prompts with inputs of 8 bits (main matrices, experts, both; UR5K-64). A little less exact, so off by default (**on in the service**, the owner's choice of 2026-12-29): KL to the default 3.6e-3 to 3.9e-3 where the default differs from itself by 2.5e-3
  (114K and 65K deep 2.2e-3 against 1.4e-3); perplexity the same.
- `WM_TRIAL=FILE`: tests read a number from that file at every launch, so two ways can be compared within one load: 1: kernels from before UR5K-59, 16: choice of positions from before UR5K-66, 32: attention by heads,
  8 + n: `WM_NEMO_BYTES=n`; the last three add up.

## What limits it now

- **Replies: memory, not multiplication.** Of 18 ms a step 100K deep the main matrices take 9.6 at 249 GB/s, the output layer 1.6 of it; experts 3.4, the choice of positions 1.6, the other card 1.2.
  The cards wait for the CPU's experts 0.2 ms, so foreseeing them can win 1 % at most (UR5K-69). The driver allows no higher memory clock.
- **Long reads: multiplication.** Products run at 60 to 70 % of what DP2A and DP4A can do at best; an SM issues at most four instructions a clock and gets 81 % of that.
- **Short additions: PCIe and RAM.** 3 % more experts in VRAM would give 3 % (UR5K-70), and tighter packing cannot give more than that.

## Ideas, none built

- **Keys and values split by positions:** each card holds every other position and attends to its own for all 16 heads; parts are put together like the addends today. Halves the conversation's memory
  (0.7 GB a card at 131K, some 430 experts more in VRAM) and the choice's reading, for one more exchange per attention block, because the K-th best score has to be agreed on. A guess: 5 to 8 % for short additions.
- **Output layer in two looks:** the weights' upper four bits for all tokens, the rest only for those that can still be among the kept ones. Exact with a bound; at most 0.7 of 18 ms.
