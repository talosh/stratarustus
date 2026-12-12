#!/usr/bin/env python3
"""Q6R-5: routed-expert load statistics from WM_DUMP_MOE_IDS traces (crates/wm-engine/src/tp/prefill.rs, moe_dump).

Each record: u32 call, u32 t, then t x 8 i32 expert ids. Both cards see the same routing, so consecutive records
with identical ids are counted once. Reports, per trace and pooled, how the arithmetic (pairs) and the weight
traffic (expert weight reads per tile, NT = 16 for t >= 384, else 8: wm_moe_gate_up_dp) distribute over experts
by assignment count, so kernels can be specialised by bucket.

usage: routes.py <trace.ids> [...]
"""
import struct
import sys
from collections import Counter

BUCKETS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 255), (256, 511), (512, 1 << 30)]


def records(path):
    with open(path, "rb") as f:
        data = f.read()
    off, prev = 0, None
    while off + 8 <= len(data):
        call, t = struct.unpack_from("<II", data, off)
        off += 8
        ids = data[off:off + t * 32]
        off += t * 32
        if ids == prev:  # the other card's copy of the same routing
            continue
        prev = ids
        yield call, t, struct.unpack(f"<{t * 8}i", ids)


def bucket(n):
    for i, (a, b) in enumerate(BUCKETS):
        if a <= n <= b:
            return i
    return len(BUCKETS) - 1


def stats(paths):
    pairs = Counter()      # pairs (arithmetic) per bucket
    experts = Counter()    # expert-calls per bucket
    tiles = Counter()      # weight reads (tiles) per bucket
    slots = Counter()      # tile slots incl. padding per bucket
    calls = 0
    tsum = Counter()
    for p in paths:
        for _call, t, ids in records(p):
            calls += 1
            tsum[t] += 1
            nt = 16 if t * 8 // 256 >= 12 else 8
            c = Counter(ids)
            for e, n in c.items():
                b = bucket(n)
                pairs[b] += n
                experts[b] += 1
                k = -(-n // nt)
                tiles[b] += k
                slots[b] += k * nt
    return calls, tsum, pairs, experts, tiles, slots


def show(name, paths):
    calls, tsum, pairs, experts, tiles, slots = stats(paths)
    P, T, S = sum(pairs.values()), sum(tiles.values()), sum(slots.values())
    if not calls:
        print(f"{name}: no records")
        return
    print(f"\n{name}: {calls} routed-expert calls (rows per call: {dict(sorted(tsum.items()))}); pair-slot use {P / S:.1%}")
    print(f"  {'pairs/expert':>13} {'experts/call':>12} {'% pairs':>8} {'% weight reads':>15} {'% slots':>8}")
    for i, (a, b) in enumerate(BUCKETS):
        if not experts[i]:
            continue
        rng = f"{a}" if a == b else (f"{a}-{b}" if b < (1 << 29) else f"{a}+")
        print(f"  {rng:>13} {experts[i] / calls:12.1f} {100 * pairs[i] / P:8.1f} {100 * tiles[i] / T:15.1f} {100 * slots[i] / S:8.1f}")


def main():
    paths = sys.argv[1:]
    for p in paths:
        show(p.rsplit("/", 1)[-1], [p])
    if len(paths) > 1:
        show("pooled", paths)


if __name__ == "__main__":
    main()
