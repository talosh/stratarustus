#!/usr/bin/env python3
"""Verdict of `bench/prec/ps.sh engine`: gates, and prompt speed with the switches off / on. Standard library only.
usage: ps_verdict.py <bench/runs/ps/engine> [mode]
One line per mode starts with ">>>": KEEP, NO GAIN, UNCLEAR, STOP or not tested."""
import csv
import glob
import os
import re
import statistics as st
import sys

ROOT = sys.argv[1]
MODES = sys.argv[2:] or [m for m in ("split", "int8", "x2f") if os.path.isdir(f"{ROOT}/{m}")]
# switch -> its counter in the engine's "[pf] PS kernel launches so far" line
COUNTER = {"WM_GR_UPC": "GR up + combine", "WM_MMQ_DUAL": "dual", "WM_MOE_DP2": "experts", "WM_ROLL": "rolled"}


def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def launched(log):
    """Launch counters of the new kernels in one engine log ({} when none ran)."""
    lines = re.findall(r"PS kernel launches so far: (.*)", log)
    return {k.strip(): int(n) for k, n in re.findall(r"([A-Za-z+ ]+) (\d+)", lines[-1])} if lines else {}


def verdict(m):
    d = f"{ROOT}/{m}"
    print(f"==================== ENGINE VERDICT: {m} ====================")
    picked = read(f"{d}/switches.txt").strip()
    if not picked:
        print(f">>> {m}: not tested (the kernel test found no faster switch)\n")
        return
    print(f"switches tested: {picked}")
    bad = []

    def gate(text, ok, name):
        print(f"{text}   {'ok' if ok else 'FAIL'}")
        if not ok:
            bad.append(name)

    sixty = re.findall(r"\b(\d+/60)\b", read(f"{d}/window-test.txt"))  # "window vs serial: 60/60", "rollback: 60/60"
    gate(f"gate 1, window test: {' and '.join(sixty) or 'no result'}", sixty == ["60/60"] * 2, "window test")
    logits = read(f"{d}/logits.txt").split("\n")[:2]
    gate(f"gate 2, output off = on, byte for byte: {', '.join(logits)}", len(logits) == 2 and all(x.endswith(" identical") for x in logits), "output changed")
    rows = {a: [r for r in csv.DictReader(read(f"{d}/{a}/rows.tsv").splitlines(), delimiter="\t")] for a in ("off", "on")}
    gains, clear = [], True
    if not bad:
        need = [COUNTER[k] for k in COUNTER if k in picked or (k != "WM_ROLL" and "WM_PS=1" in picked)]
        logs = {a: [launched(read(p)) for p in glob.glob(f"{d}/{a}/raw/*.log")] for a in ("off", "on")}
        ok = bool(logs["on"]) and all(n.get(k, 0) > 0 for n in logs["on"] for k in need) and not any(logs["off"])
        gate(f"gate 3, new kernels ran in every 'on' run and in no 'off' run: {sum(all(n.get(k, 0) > 0 for k in need) for n in logs['on'])} of "
             f"{len(logs['on'])} on, {sum(map(bool, logs['off']))} of {len(logs['off'])} off", ok, "switches not in effect")
        for c in ("src-8k", "src-32k"):
            of = {a: [r for r in rows[a] if r["tag"].startswith(c + "-")] for a in rows}
            tps = {a: [float(r["prefill_tps"]) for r in of[a] if r["prefill_tps"]] for a in of}
            if not tps["off"] or not tps["on"] or any(len(tps[a]) != len(of[a]) for a in of):
                print(f"{c}: a run failed (see {d}/*/raw/{c}-*.log)")
                bad.append(f"{c} run failed")
                continue
            off, on = tps["off"], tps["on"]
            g = st.median(on) / st.median(off) - 1
            apart = min(on) > max(off)
            ids = {a: [read(p) for p in glob.glob(f"{d}/{a}/raw/{c}-*.ids")] for a in of}
            same = len(ids["off"]) == len(off) and len(ids["on"]) == len(on) and len(set(ids["off"] + ids["on"])) == 1 and bool(ids["on"][0].strip())
            vram = {a: max(int(r[k] or 0) for r in of[a] for k in ("peak_used0", "peak_used1")) for a in of}
            plan = {a: "/".join(sorted({x for p in glob.glob(f"{d}/{a}/raw/{c}-*.log") for x in re.findall(r"chunk plan: (\d+) rows", read(p))[:1]})) or "?" for a in of}
            print(f"{c} (context {of['on'][0]['cap']}): prompt {st.median(off):.0f} -> {st.median(on):.0f} t/s = {100 * g:+.1f}%"
                  f"   off {min(off):.0f}..{max(off):.0f}, on {min(on):.0f}..{max(on):.0f}, {len(off)} + {len(on)} runs{'' if apart else ' (ranges overlap)'}"
                  f"   answer {'equal' if same else 'DIFFERENT'}   chunk {plan['off']} -> {plan['on']} rows   most VRAM {vram['off']} -> {vram['on']} MiB")
            gains.append(g)
            clear &= apart and g > 0.01
            if not same:
                bad.append(f"{c} answer changed")
    span = f"{100 * min(gains):+.1f}% to {100 * max(gains):+.1f}% prompt speed" if gains else ""
    if bad:
        print(f">>> {m}: STOP, do not use: {', '.join(bad)}")
    elif clear:
        print(f">>> {m}: *** KEEP *** {span}, output unchanged")
    elif max(gains) < 0.005 or min(gains) < -0.005:
        print(f">>> {m}: NO GAIN ({span}): leave the switches off")
    else:
        print(f">>> {m}: UNCLEAR ({span}): leave the switches off")
    print()


for mode in MODES:
    verdict(mode)
