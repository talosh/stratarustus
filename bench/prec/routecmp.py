#!/usr/bin/env python3
"""PP-12: compare natural routing dumps (WM_ROUTE_DUMP) of a reference run and test runs on the same fixture.

usage: routecmp.py <ref.routes> <test.routes>... [--from P] [--json out.json]

Record (84 bytes, little endian): u32 pos, u16 layer, u16 card, i32 ids[8] (rank order), f32 w[8], u32 id9,
f32 logit8, f32 logit9 (router logits of ranks 8 and 9).
Each (pos, layer) is one logical decision: both cards' records are required and must agree (ids and weight bits), or
the script fails. Records repeated for a (pos, layer) (e.g. a rolled-back window re-run) keep the last one; their
count is reported. Per test run, over the positions both runs cover (>= --from):
  decisions, set mismatches (rate), order-only changes, experts replaced, changed probability mass
  (sum over dropped experts of the reference weight, and over added experts of the test weight, halved),
  reference rank-8/9 logit margin (median over all decisions vs over mismatches), first divergent position,
  mean paired overlap |A n B| / 8, and mismatches per layer (top 5).
"""
import json
import struct
import sys
from collections import Counter, defaultdict

REC = struct.Struct("<IHH8i8fIff")
assert REC.size == 84


def load(path):
    raw = defaultdict(dict)  # (pos, layer) -> card -> record
    repeats = 0
    with open(path, "rb") as f:
        data = f.read()
    if len(data) % REC.size:
        sys.exit(f"{path}: {len(data)} bytes is not a whole number of {REC.size}-byte records")
    for off in range(0, len(data), REC.size):
        r = REC.unpack_from(data, off)
        pos, layer, card = r[0], r[1], r[2]
        ids, w, id9, l8, l9 = r[3:11], r[11:19], r[19], r[20], r[21]
        if card not in (0, 1):
            sys.exit(f"{path}: card {card} at ({pos}, {layer})")
        if len(set(ids)) != 8 or not all(0 <= i < 256 for i in ids):
            sys.exit(f"{path}: invalid ids at ({pos}, {layer}, card {card}): {ids}")
        if card in raw[(pos, layer)]:
            repeats += 1
        raw[(pos, layer)][card] = (ids, w, id9, l8, l9)
    out = {}
    for key, cards in raw.items():
        if set(cards) != {0, 1}:
            sys.exit(f"{path}: ({key[0]}, {key[1]}) has cards {sorted(cards)} only")
        a, b = cards[0], cards[1]
        if a[0] != b[0] or [struct.pack('<f', x) for x in a[1]] != [struct.pack('<f', x) for x in b[1]]:
            sys.exit(f"{path}: cards disagree at ({key[0]}, {key[1]}): {a[0]} vs {b[0]}")
        out[key] = a
    return out, repeats


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def compare(ref, test, frm):
    keys = sorted(k for k in ref if k[0] >= frm)
    missing = [k for k in keys if k not in test]
    if missing:
        sys.exit(f"test run lacks {len(missing)} of the reference's decisions (first {missing[0]})")
    st = Counter()
    mass = 0.0
    first = None
    overlap = 0
    per_layer = Counter()
    margins_all, margins_mis = [], []
    for k in keys:
        ra, ta = ref[k], test[k]
        ri, rw, _, l8, l9 = ra
        ti, tw = ta[0], ta[1]
        st["decisions"] += 1
        margins_all.append(l8 - l9)
        sr, s_t = set(ri), set(ti)
        overlap += len(sr & s_t)
        if ri == ti:
            st["identical"] += 1
            continue
        if sr == s_t:
            st["order_only"] += 1
            continue
        st["set_mismatch"] += 1
        st["replaced"] += len(sr - s_t)
        per_layer[k[1]] += 1
        margins_mis.append(l8 - l9)
        mass += 0.5 * (sum(w for i, w in zip(ri, rw) if i not in s_t) + sum(w for i, w in zip(ti, tw) if i not in sr))
        if first is None or k[0] < first:
            first = k[0]
    n = st["decisions"]
    return {
        "decisions": n,
        "positions": len({k[0] for k in keys}),
        "layers": len({k[1] for k in keys}),
        "identical": st["identical"],
        "order_only": st["order_only"],
        "set_mismatch": st["set_mismatch"],
        "set_mismatch_rate": st["set_mismatch"] / n if n else 0.0,
        "replaced": st["replaced"],
        "changed_mass_mean_per_mismatch": mass / st["set_mismatch"] if st["set_mismatch"] else 0.0,
        "changed_mass_total": mass,
        "ref_margin89_median_all": median(margins_all),
        "ref_margin89_median_mismatch": median(margins_mis),
        "first_divergent_pos": first,
        "mean_overlap": overlap / (8 * n) if n else 0.0,
        "top_layers": per_layer.most_common(5),
    }


def main():
    args = sys.argv[1:]
    frm, jout = 0, None
    if "--from" in args:
        i = args.index("--from")
        frm = int(args[i + 1])
        del args[i:i + 2]
    if "--json" in args:
        i = args.index("--json")
        jout = args[i + 1]
        del args[i:i + 2]
    ref, rr = load(args[0])
    print(f"reference {args[0]}: {len(ref)} decisions ({rr} repeated records), cards agree everywhere")
    res = {}
    for t in args[1:]:
        test, tr = load(t)
        c = compare(ref, test, frm)
        c["repeated_records"] = tr
        res[t] = c
        print(f"{t}: {c['decisions']} decisions ({c['positions']} pos x {c['layers']} layers): set mismatch {c['set_mismatch']} "
              f"({100 * c['set_mismatch_rate']:.3f}%), order-only {c['order_only']}, replaced {c['replaced']}, "
              f"changed mass/mismatch {c['changed_mass_mean_per_mismatch']:.4f}, margin89 median all {c['ref_margin89_median_all']:.4f} "
              f"vs mismatches {c['ref_margin89_median_mismatch']:.4f}, first divergence pos {c['first_divergent_pos']}, "
              f"overlap {c['mean_overlap']:.5f}, top layers {c['top_layers']}")
    if jout:
        with open(jout, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
