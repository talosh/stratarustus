#!/usr/bin/env python3
"""Prompt-speed A/B of kernel switches inside one engine process (no model reload per arm).

    python3 bench/serve/prompt_ab.py --exe target/release/strata-wm --switch tc_late --switch gdn_keep \
        --arms 00,10,01,11 --fixture mix-32k --sizes 0:4,512:16 --out bench/runs/<id>

A kernel switch is a function-local `static const bool on` that is read from the environment once. This script starts the
engine, then writes the switches' bytes in its own child process (/proc/<pid>/mem) between requests: an arm is one digit per
--switch. Balanced: with A arms there are A prompts (the fixture behind different first tokens); in round r prompt i runs
arm (i + r) % A, so after A rounds every prompt met every arm once and the arms are interleaved. The first token and its
top logprobs must agree across the arms of a prompt. A request that reused cached rows is an error, not a sample.
"""
import argparse
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from engine_ab import CTX, W, ids  # noqa: E402


class Switches:
    def __init__(self, exe, pid, names):
        nm = subprocess.run(["nm", exe], capture_output=True, text=True, check=True).stdout
        base = min(int(l.split("-")[0], 16) for l in open(f"/proc/{pid}/maps") if l.rstrip().endswith(os.path.realpath(exe)))
        self.mem, self.at = open(f"/proc/{pid}/mem", "r+b", 0), {}
        for n in names:
            # _ZZN<namespace><len><name>E<argument types>E2on or _ZZL<len><name><argument types>E2on, and its guard _ZGV...
            v = re.findall(rf"^([0-9a-f]+) [bBdD] _ZZ\w*{len(n)}{n}E?[a-z]+E2on$", nm, re.M)
            g = re.findall(rf"^([0-9a-f]+) [bBdD] _ZGVZ\w*{len(n)}{n}E?[a-z]+E2on$", nm, re.M)
            if len(v) != 1 or len(g) != 1:
                raise SystemExit(f"switch {n}: {len(v)} flags, {len(g)} guards in {exe}")
            self.at[n] = (base + int(v[0], 16), base + int(g[0], 16))

    def byte(self, a, v=None):
        self.mem.seek(a)
        if v is None:
            return self.mem.read(1)[0]
        self.mem.write(bytes([v]))

    def set(self, n, on):
        flag, guard = self.at[n]
        if not self.byte(guard):
            raise SystemExit(f"switch {n} was never read: the warm-up prompt did not reach it")
        self.byte(flag, int(on))
        assert self.byte(flag) == int(on)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--switch", action="append", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--fixture", default="mix-32k")
    ap.add_argument("--sizes", default="0:0", help="tokens:rounds,... of the fixture (0 tokens: all of it; 0 rounds: one per arm)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    arms = args.arms.split(",")
    assert all(len(a) == len(args.switch) and set(a) <= {"0", "1"} for a in arms)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", "WM_SPEC_LENIENT": "0"}
    cmd = [args.exe, "--serve", "--max-context", "147456", "--no-embed", "--vram-reserve-mib", "700", "--layer-split", "auto", *W]
    conf = {"exe": args.exe, "sha256": subprocess.run(["sha256sum", args.exe], capture_output=True, text=True).stdout[:64], "cmd": cmd,
            "env": {k: v for k, v in env.items() if k.startswith(("WM_", "CUDA_"))}, "switches": args.switch, "arms": arms}
    full, bad, t0 = ids(CTX / f"{args.fixture}.tokens"), 0, time.time()
    with open(out / f"engine-{args.fixture}.log", "w") as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env)
        try:
            if not any(l.startswith("READY") for l in p.stdout):
                raise SystemExit(f"engine gone, see {err.name}")
            print(f"ready after {time.time() - t0:.0f} s", flush=True)

            def ask(first, toks):
                p.stdin.write(f"GEN 1 logprobs=5 {','.join(map(str, [first] + toks))}\n")
                p.stdin.flush()
                lines = []
                for line in p.stdout:
                    w = line.split()
                    if w and w[0] in ("T", "LP"):
                        lines.append(line.strip())
                    elif w and w[0] == "DONE":
                        return lines, int(w[2]), float(w[3])
                    elif w and w[0] == "ERR":
                        break
                raise SystemExit(f"{line.strip()} (log {err.name})")

            first, sw = 1000, None
            for size, rounds in (map(int, x.split(":")) for x in args.sizes.split(",")):
                body, rows = full[: size - 1] if size else full, []
                for _ in range(1 if len(body) > 8192 else 4):  # warm-up: scratch buffers, clocks; reads every switch once
                    first += 1
                    ask(first, body)
                sw = sw or Switches(args.exe, p.pid, args.switch)
                for r in range(rounds or len(arms)):
                    # a prompt is met again only after len(arms) others, so the engine's prefix cache holds none of it
                    for i in range(len(arms)):
                        arm = arms[(i + r) % len(arms)]
                        for n, c in zip(args.switch, arm):
                            sw.set(n, c == "1")
                        lines, n, ms = ask(first + 1 + i, body)
                        if n != len(body) + 1:
                            raise SystemExit(f"round {r} prompt {i}: {n} of {len(body) + 1} rows read, the rest was reused")
                        rows.append({"round": r, "prompt": i, "arm": arm, "rows": n, "prompt_ms": ms, "tps": n / ms * 1000, "out": lines})
                first += len(arms)
                bad += report(rows, args.switch, arms, out / f"{args.fixture}-{len(body) + 1}.json", conf)
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(timeout=60)
        finally:
            if p.poll() is None:
                p.kill()
    print(f"{time.time() - t0:.0f} s")
    return 1 if bad else 0


def report(rows, switches, arms, path, conf):
    differ = sorted({(x["prompt"], x["arm"]) for x in rows for y in rows if y["prompt"] == x["prompt"] and y["out"] != x["out"]})
    print(f"{rows[0]['rows']} tokens; arm digits: {' '.join(switches)}")
    med = {}
    for a in arms:
        v = [x["tps"] for x in rows if x["arm"] == a]
        med[a] = statistics.median(v)
        print(f"  {a}  median {med[a]:7.1f} t/s ({1000 * rows[0]['rows'] / med[a]:7.1f} ms) of {len(v)}:" + "".join(f" {x:.0f}" for x in v[:8]))
    # switches that always flip together (arms 000,111) can only be measured as one
    cols = {}
    for i, n in enumerate(switches):
        cols.setdefault("".join(a[i] for a in arms), []).append(n)
    names = ["+".join(v) for v in cols.values()]
    eff = effects([{**x, "arm": "".join(c[arms.index(x["arm"])] for c in cols)} for x in rows], len(cols))
    for n, (e, se) in zip(names, eff):
        print(f"  {n:12} {100 * e:+.2f}%  (se {100 * se:.2f}%)")
    print("  first token and logprobs: " + (f"DIFFER {differ}" if differ else "identical across arms"), flush=True)
    path.write_text(json.dumps({**conf, "median_tps": med, "effects": dict(zip(names, eff)), "differ": differ, "rows": rows}, indent=1))
    return len(differ)


def effects(rows, k):
    """Least squares on log t/s: one effect per switch, plus a quadratic drift over the run (the cards warm up). Rows more
    than 4 robust standard deviations off the first fit (a clock dip during a short prompt) are left out of the second."""
    keep = list(enumerate(rows))
    for _ in range(3):
        out, left = fit(keep, len(rows), k)
        sd = 1.4826 * statistics.median(abs(v) for v in left)
        kept = [r for r, v in zip(keep, left) if abs(v) <= max(4 * sd, 1e-4)]
        if len(kept) == len(keep):
            break
        keep = kept
    return out


def fit(rows, n, k):
    X = [[1, i / n - 0.5, (i / n - 0.5) ** 2, *map(int, r["arm"])] for i, r in rows]
    y, m = [math.log(r["tps"]) for _, r in rows], 3 + k
    # normal equations with the identity alongside: Gauss-Jordan gives the coefficients and (X'X)^-1
    A = [[sum(x[i] * x[j] for x in X) for j in range(m)] + [sum(x[i] * v for x, v in zip(X, y))] + [float(i == j) for j in range(m)] for i in range(m)]
    for i in range(m):
        q = max(range(i, m), key=lambda r: abs(A[r][i]))
        A[i], A[q] = A[q], A[i]
        A[i] = [v / A[i][i] for v in A[i]]
        for r in range(m):
            if r != i:
                A[r] = [a - A[r][i] * b for a, b in zip(A[r], A[i])]
    b = [A[i][m] for i in range(m)]
    left = [v - sum(p * q for p, q in zip(b, x)) for x, v in zip(X, y)]
    s2 = sum(v * v for v in left) / max(1, len(rows) - m)
    return [(math.expm1(b[3 + i]), math.exp(b[3 + i]) * math.sqrt(s2 * A[3 + i][m + 1 + 3 + i])) for i in range(k)], left


if __name__ == "__main__":
    sys.exit(main())
