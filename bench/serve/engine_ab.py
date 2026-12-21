#!/usr/bin/env python3
"""Interleaved A/B of one or two engine setups over the serve line protocol: output identity and speed.

    python3 bench/serve/engine_ab.py --arm a=/path/strata-wm:WM_NVLINK=0 --arm b=/path/strata-wm:WM_NVLINK=1 \
        --order abba --out bench/runs/<id> [--vision MMPROJ-IS-NOT-NEEDED]

An arm is name=EXE[:ENV=V[,ENV=V...]]. Each letter of --order starts that arm's engine fresh and runs the same script:
cold prompts (prefill t/s from the engine's prompt_ms), greedy decode, sampled decode with the drafter, and a small
extension turn. Token ids and printed top logprobs of every request are compared across all runs of all arms.
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
MD = pathlib.Path(os.environ.get("MD", "/nvme/stratarustus-data/models/qwen4-35b-a3b"))
CTX = pathlib.Path(os.environ.get("CTX", "/nvme/stratarustus-data/ctx"))
W = [str(MD / "trunk40-UD-Q6_K_XL.gguf"), str(MD / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")]


def ids(path):
    return [int(x) for x in path.read_text().replace("\n", ",").split(",") if x.strip()]


def script(long_ctx=False):
    """(kind, label, request line). Every prompt starts with its own token, so nothing is reused between them."""
    p = ROOT / "bench/m5/prompts"
    j = lambda x: ",".join(map(str, x))
    out = []
    for i, n in enumerate(("mix-8k", "mix-32k", "mix-64k")):
        out.append(("prefill", n, f"GEN 1 logprobs=5 {j([1000 + i] + ids(CTX / f'{n}.tokens'))}"))
    for i, n in enumerate(("l4-prose", "l4-code1", "l4-json")):
        head = [2000 + i] + ids(p / f"{n}.ids")
        out.append(("greedy", n, f"GEN 200 {j(head)}"))
        out.append(("sampled", n, f"GEN 200 temperature=0.7 top_k=20 top_p=0.8 seed=7 {j([3000 + i] + head[1:])}"))
    long = [4000] + ids(CTX / "mix-32k.tokens")
    out.append(("prefill", "mix-32k-again", f"GEN 1 {j(long)}"))
    out.append(("greedy", "at-32k", f"GEN 160 logprobs=5 {j(long + [198, 785])}"))
    out.append(("sampled", "at-32k", f"GEN 200 temperature=0.7 top_k=20 top_p=0.8 seed=11 {j(long + [198, 785, 1150])}"))
    if long_ctx:  # --long: ~112K tokens, the three mix fixtures back to back
        big = [5000] + ids(CTX / "mix-64k.tokens") + ids(CTX / "mix-32k.tokens") + ids(CTX / "mix-16k.tokens")
        out.append(("prefill", "112k", f"GEN 1 {j(big)}"))
        out.append(("greedy", "at-112k", f"GEN 160 logprobs=5 {j(big + [198, 785])}"))
        out.append(("sampled", "at-112k", f"GEN 200 temperature=0.7 top_k=20 top_p=0.8 seed=11 {j(big + [198, 785, 1150])}"))
    return out


def run(exe, env_extra, extra_args, reps, log, long_ctx=False):
    cmd = [exe, "--serve", "--max-context", "147456", "--no-embed", "--vram-reserve-mib", "700", "--layer-split", "auto", *extra_args, *W]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "WM_Q8_PLANES": "1", "WM_GRAPH": "1", "WM_SPEC_LENIENT": "0", **env_extra}
    with open(log, "w") as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env)
        for line in p.stdout:
            if line.startswith("READY"):
                break
        rows = []
        for rep in range(reps):
            for kind, label, req in script(long_ctx):
                t = time.time()
                p.stdin.write(req + "\n")
                p.stdin.flush()
                out, done = [], None
                for line in p.stdout:
                    w = line.split()
                    if w and w[0] in ("T", "LP", "ERR"):
                        out.append(line.strip())
                    if w and w[0] == "DONE":
                        done = w
                        break
                    if w and w[0] == "ERR":
                        break
                if done is None:
                    raise SystemExit(f"{label}: {out[-1] if out else 'engine gone'} (log {log})")
                made, n, prompt_ms, dec_ms = int(done[1]), int(done[2]), float(done[3]), float(done[4])
                rows.append({"rep": rep, "kind": kind, "label": label, "made": made, "n": n, "prompt_ms": prompt_ms,
                             "dec_ms": dec_ms, "accepted": int(done[6]), "drafted": int(done[7]), "wall_s": round(time.time() - t, 3), "out": out})
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=180)
    return rows


def rate(r):
    if r["kind"] == "prefill":
        return r["n"] / r["prompt_ms"] * 1000
    return r["made"] / r["dec_ms"] * 1000 if r["dec_ms"] else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--order", default="abba")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long", action="store_true", help="add a ~112K-token prompt and decode at that length")
    args, extra = ap.parse_known_args()
    arms = {}
    for a in args.arm:
        name, spec = a.split("=", 1)
        exe, _, envs = spec.partition(":")
        arms[name] = (exe, dict(e.split("=", 1) for e in envs.split(",") if e))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, name in enumerate(args.order):
        exe, env = arms[name]
        rows = run(exe, env, extra, args.reps, out / f"engine-{i}-{name}.log", args.long)
        runs.append((name, rows))
        print(f"run {i} ({name}) done", flush=True)
    # identity: every run must give the same lines for every request
    ref = {(r["rep"], r["kind"], r["label"]): r["out"] for r in runs[0][1]}
    differ = sorted({f"{n}:{r['kind']}:{r['label']}:rep{r['rep']}" for n, rows in runs for r in rows if ref[(r["rep"], r["kind"], r["label"])] != r["out"]})
    table = {}
    for name, rows in runs:
        for r in rows:
            table.setdefault((r["kind"], r["label"]), {}).setdefault(name, []).append(rate(r))
    summary = {"arms": {k: {"exe": v[0], "env": v[1]} for k, v in arms.items()}, "order": args.order, "reps": args.reps,
               "extra_args": extra, "long": args.long, "differ": differ, "rates": {}}
    names = sorted(arms)
    print(f"{'kind':8} {'label':14} " + " ".join(f"{n:>9}" for n in names) + "   change (t/s, median)")
    for key, by in table.items():
        med = {n: statistics.median(by[n]) for n in names if n in by}
        summary["rates"]["/".join(key)] = {n: {"median": round(med[n], 1), "all": [round(x, 1) for x in by[n]]} for n in med}
        change = f"{(med[names[-1]] / med[names[0]] - 1) * 100:+.1f}%" if len(med) > 1 else ""
        print(f"{key[0]:8} {key[1]:14} " + " ".join(f"{med.get(n, 0):9.1f}" for n in names) + f"   {change}")
    print("outputs:", "IDENTICAL in every run" if not differ else f"DIFFER: {differ}")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    json.dump([{"arm": n, "rows": rows} for n, rows in runs], open(out / "runs.json", "w"))


if __name__ == "__main__":
    main()
