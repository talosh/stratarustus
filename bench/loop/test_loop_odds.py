#!/usr/bin/env python3
"""Self-test of loop_odds.py on synthetic dumps whose answers are known. usage: test_loop_odds.py (prints "ok")"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_odds as L  # noqa: E402

V, EXIT, PARA, DOT = 400, 7, 5, 30


def write_dump(path, pos0, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(rows, dtype='<f4')
    path.write_bytes(struct.pack('<3i', 0x53474F4C, a.shape[0], a.shape[1]) + b'\0' * 4 + struct.pack('<q', pos0) + a.tobytes())


def main():
    # the engine's dist_top by hand: top-3 of [3, 2, 1, 0] -> 1, e^-1, e^-2; top-p 0.9 keeps two
    got = L.live(np.array([3.0, 2.0, 1.0, 0.0]), {"temperature": 1.0, "top_k": 3, "top_p": 0.9, "min_p": 0.0})
    want = {0: 1 / (1 + np.exp(-1)), 1: np.exp(-1) / (1 + np.exp(-1))}
    assert set(got) == set(want) and all(abs(got[k] - want[k]) < 1e-12 for k in want), got
    assert L.copy_target([1, 2, 3, 4, 5, 1, 2, 3, 4], 0, 8) == (5, 4)
    assert L.copy_target([1, 2, 3, 9, 5, 1, 2, 3], 0, 7) is None          # a 3-token match is below MIN_MATCH

    rng = np.random.default_rng(1)
    t0 = 10
    sent = [[20, 21, 22, DOT], [23, 24, DOT], [20, 25, DOT], [26, DOT]]
    ids = list(range(100, 110))
    order = [0, 1, 2, 3, 0, 2, 1, 3, 0, 1, 2, 3, 2, 0, 1, 3] * 2
    for k in order:
        ids += sent[k] + [PARA]
    ids += [20]
    n = len(ids)
    breaks = [j for j in range(t0, n - 1) if ids[j] == PARA]
    labels = ["plan", "onset"] + [f"loop {k}" for k in range(len(breaks) - 2)]
    meta = {"name": "loop-s", "n": n, "think_start": t0, "score_tail": n - t0 + 1,
            "decisions": [{"label": lab, "row_a": j - 1, "row_b": j} for lab, j in zip(labels, breaks)],
            "exits": [], "exit_ids": [EXIT], "newline_ids": [9],
            "sampling": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fdir, ddir = td / "fx", td / "dumps"
        fdir.mkdir()
        (fdir / "loop-s.json").write_text(json.dumps(meta))
        (fdir / "loop-s.tokens").write_text(",".join(map(str, ids)))
        pos0 = t0 - 2
        base = rng.normal(0, 2, size=(n - 1 - pos0, V))
        for i in range(base.shape[0]):
            r = pos0 + i
            base[i, ids[r + 1] if r + 1 < n else 0] += 6        # the text is likely
            base[i, EXIT] = np.log(0.05) + np.log(np.exp(base[i]).sum() - np.exp(base[i, EXIT]))   # ~5% leaving
        write_dump(ddir / "loop-s/ref/logits.bin", pos0, base)
        write_dump(ddir / "loop-s/same/logits.bin", pos0, base)
        for name, d in (("down", -0.5), ("up", +0.5)):
            x = base.copy(); x[:, EXIT] += d
            write_dump(ddir / f"loop-s/{name}/logits.bin", pos0, x)
        x = base.copy()
        for i in range(x.shape[0]):
            t = L.copy_target(ids, t0, pos0 + i) if pos0 + i >= t0 - 1 else None
            if t:
                x[i, t[0]] += 0.3
        write_dump(ddir / "loop-s/copy/logits.bin", pos0, x)
        write_dump(ddir / "loop-s/short/logits.bin", pos0, base[: base.shape[0] // 2])   # a run that died half way
        f = ddir / "loop-s/short/logits.bin"; f.write_bytes(f.read_bytes() + b"LOGS")     # plus a cut-off record
        x = base.copy(); x[3, :] = np.nan
        write_dump(ddir / "loop-s/nan/logits.bin", pos0, x)
        out = subprocess.run([sys.executable, str(HERE / "loop_odds.py"), str(fdir), str(ddir), "--ref", "ref",
                              "--configs", "same,down,up,copy,absent,short,nan"], capture_output=True, text=True, check=True).stdout
    v = {l.split(":")[0][4:]: l for l in out.splitlines() if l.startswith(">>> ")}
    for k, want in (("same", "NO TILT"), ("down", "TILTS TOWARD LOOPING"), ("up", "TILTS TOWARD LEAVING"),
                    ("copy", "TILTS TOWARD LOOPING"), ("absent", "NOT RUN"), ("short", "INCOMPLETE (loop-s ("),
                    ("nan", "INCOMPLETE (loop-s (1 non-finite rows))")):
        assert want in v[k], (k, v[k], out)
    assert "exit +0.000" in v["same"] and "copy +0.000" in v["same"], v["same"]
    assert "the loop is the model's own" not in v["model (ref)"], v["model (ref)"]   # 5% per sentence end
    print("ok")


if __name__ == "__main__":
    main()
