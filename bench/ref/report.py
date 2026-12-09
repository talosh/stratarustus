#!/usr/bin/env python3
"""Summarise bench/ref/run.py arms into a Markdown table (median over reps, min-max in brackets).

usage: python3 -I bench/ref/report.py ARM_DIR [ARM_DIR ...]
Columns per case: prompt tokens, prefill t/s, decode t/s, TTFT s, window gap p50/p99 ms, completion tokens.
Also prints per-arm peak VRAM per GPU and the engine's peak RSS (VmHWM) from gpu.csv / results.jsonl.
"""
import csv, json, os, statistics, sys
from collections import defaultdict


def med(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    return statistics.median(xs), min(xs), max(xs)


def fmt(t, nd=1):
    m, lo, hi = t
    if m is None:
        return "–"
    if lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ({lo:.{nd}f}–{hi:.{nd}f})"


def arm_rows(d):
    recs = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"))]
    by = defaultdict(list)
    for r in recs:
        by[r["case"]].append(r)
    order = list(dict.fromkeys(r["case"] for r in recs))
    out = []
    for c in order:
        rs = [r for r in by[c] if r.get("ok")]
        fails = len(by[c]) - len(rs)
        out.append((c, len(rs), fails,
                    med([r.get("prompt_tokens") for r in rs]), med([r.get("prefill_tps") for r in rs]),
                    med([r.get("decode_tps") for r in rs]), med([r.get("ttft_s") for r in rs]),
                    med([r.get("gap_p50_ms") for r in rs]), med([r.get("gap_p99_ms") for r in rs]),
                    med([r.get("completion_tokens") for r in rs])))
    peak = defaultdict(int)
    try:
        for row in csv.DictReader(open(os.path.join(d, "gpu.csv"))):
            peak[row["gpu"]] = max(peak[row["gpu"]], int(float(row["mem_mib"])))
    except (OSError, KeyError, ValueError):
        pass
    hwm = max([r.get("engine_hwm_gib") or 0 for r in recs] or [0])
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    return out, dict(peak), hwm, meta


def main():
    for d in sys.argv[1:]:
        rows, peak, hwm, meta = arm_rows(d)
        print(f"\n### {os.path.basename(os.path.normpath(d))}\n")
        print(f"load {meta.get('load_s')} s; peak VRAM MiB {peak}; engine peak RSS {hwm} GiB; exe `{meta.get('exe')}`\n")
        print("| case | n | prompt tok | prefill t/s | decode t/s | TTFT s | window gap p50 ms | p99 ms | gen tok |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c, n, fails, pt, pf, dec, ttft, g50, g99, gen in rows:
            print(f"| {c} | {n}{f' ({fails} failed)' if fails else ''} | {fmt(pt, 0)} | {fmt(pf)} | {fmt(dec)} | "
                  f"{fmt(ttft, 2)} | {fmt(g50)} | {fmt(g99)} | {fmt(gen, 0)} |")


if __name__ == "__main__":
    main()
