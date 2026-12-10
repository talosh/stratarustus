"""Paired A/B for H2 greedy decode (OPTIMIZATION_TRIALS.md, "Establish the baseline").

Run from the repository root after a release build. Each arm is NAME[:ENV1=v,ENV2=v][@binary]; samples run in ABBA
order, each preceded by a GPU preflight (no compute apps, production off). Writes, under the run directory:
  config.json   resolved command, arms (binary sha256, env, engine settings line), model sizes, prompt, order
  results.jsonl one line per sample: arm, median / p10 / p90 steady forward ms, first forward ms (graph capture), first decode ms,
                emitted tokens per wall second including argmax, TTFT, host enqueue, ids sha256
  summary.json  per-arm medians and the paired differences (candidate - baseline, ms)
  raw/          stderr, ids and the per-token timing JSON of every sample (gitignored)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

MODELS = ["trunk40-UD-Q6_K_XL.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]
PROMPT = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369]


def parse_arm(s):
    """NAME[:ENV=v,ENV=v][@binary]"""
    s, _, binary = s.partition("@")
    name, _, rest = s.partition(":")
    env = dict(kv.split("=", 1) for kv in rest.split(",") if kv)
    return dict(name=name, env=env, binary=binary or "target/release/strata-wm")


def cubin_archs(binary):
    """sm_xx targets embedded in the binary (cuobjdump), e.g. "sm_61" or "sm_61,sm_75"."""
    cuobjdump = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.9")) / "bin" / "cuobjdump"
    try:
        out = subprocess.check_output([str(cuobjdump), "--list-elf", binary], text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return ",".join(sorted(set(re.findall(r"sm_\d+", out)))) or "unknown"


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))]


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model_dir", type=Path)
ap.add_argument("run_dir", type=Path)
ap.add_argument("--arm", action="append", required=True, help="NAME[:ENV=v,ENV=v][@binary]; first arm is the baseline")
ap.add_argument("--pairs", type=int, default=4)
ap.add_argument("--max-new", type=int, default=128)
ap.add_argument("--tokens", default=",".join(map(str, PROMPT)))
ap.add_argument("--tokens-file", type=Path, help="prompt ids file (overrides --tokens)")
ap.add_argument("--common-env", default="WM_Q8_PLANES=1,WM_GRAPH=1", help="env applied to every arm before its own")
ap.add_argument("--allow-id-mismatch", action="store_true", help="arms may emit different ids (non-bit-identical trial)")
ap.add_argument("--sample-vram", action="store_true", help="sample per-GPU memory usage every 100 ms")
args = ap.parse_args()

arms = [parse_arm(a) for a in args.arm]
common = dict(kv.split("=", 1) for kv in args.common_env.split(",") if kv)
run, raw = args.run_dir, args.run_dir / "raw"
raw.mkdir(parents=True, exist_ok=True)
order = []
for p in range(args.pairs):
    order += [0, 1] if p % 2 == 0 else [1, 0]
if len(arms) > 2:
    order = [i for p in range(args.pairs) for i in (range(len(arms)) if p % 2 == 0 else reversed(range(len(arms))))]
prompt_arg = ["--tokens-file", str(args.tokens_file)] if args.tokens_file else ["--tokens", args.tokens]
prompt_ids = [int(token) for token in re.split(r"[,\s]+", (args.tokens_file.read_text() if args.tokens_file else args.tokens).strip()) if token]
if len(arms) < 2 or len({arm["name"] for arm in arms}) != len(arms) or args.pairs < 1:
    ap.error("supply at least two distinct arm names and a positive pair count")
if not prompt_ids or args.max_new < 0 or len(prompt_ids) + args.max_new > 2048:
    ap.error("supply a nonempty prompt and nonnegative generation count fitting the 2048-token context")
cmd = ["generate", "--gpus", "0,1", "--tp"] + prompt_arg + ["--max-new", str(args.max_new)]
files = [str(args.model_dir / m) for m in MODELS]
config = dict(command=cmd + MODELS, common_env=common, order=order, pairs=args.pairs,
              arms=[dict(a, binary_sha256=hashlib.sha256(Path(a["binary"]).read_bytes()).hexdigest()) for a in arms],
              git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()),
              model_bytes=[(args.model_dir / m).stat().st_size for m in MODELS],
              device=subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().replace("\n", " + "),
              cuda_arch=cubin_archs(arms[0]["binary"]), host_cpu_target="westmere",
              vram_sample_interval_ms=100 if args.sample_vram else None,
              sampling="greedy", prompt_ids=prompt_ids, context_capacity=2048,
              metrics="steady forward = median of decode forwards 2..N; first_forward = prompt token 0 (graph capture in graph mode); "
                      "emitted t/s = max_new / decode wall incl. host argmax")
results, ids_by_arm, settings, speculation = [], {}, {}, {}
with (run / "results.jsonl").open("x") as out:
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for i, a in enumerate(order):
        arm = arms[a]
        smi = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        ctl = subprocess.check_output(["llama-ctl", "status"], text=True, stderr=subprocess.STDOUT)
        (raw / f"preflight-{i}.txt").write_text(smi + ctl)
        if smi.strip() or not re.search(r"^selected:\s+off\b", ctl, re.M):
            raise SystemExit("GPU busy or production on; see preflight file")
        tj = raw / f"timings-{i}.json"
        env = {k: v for k, v in os.environ.items() if not k.startswith("WM_")}
        env.update(common)
        env.update(arm["env"])
        vram = raw / f"vram-{i}.csv"
        with vram.open("w") if args.sample_vram else open(os.devnull, "w") as vram_log:
            monitor = None
            if args.sample_vram:
                monitor = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
                    stdout=vram_log,
                )
            try:
                proc = subprocess.run([arm["binary"]] + cmd + ["--timings-out", str(tj)] + files, env=env, capture_output=True)
            finally:
                if monitor is not None:
                    monitor.terminate()
                    monitor.wait()
        (raw / f"sample-{i}.stderr").write_bytes(proc.stderr)
        (raw / f"sample-{i}.ids").write_bytes(proc.stdout)
        if proc.returncode:
            raise SystemExit(f"sample {i} ({arm['name']}) failed:\n{proc.stderr.decode()[-2000:]}")
        t = json.loads(tj.read_text())
        if settings.setdefault(arm["name"], t["engine"]) != t["engine"]:
            raise SystemExit(f"sample {i}: resolved engine settings changed")
        if speculation.setdefault(arm["name"], t.get("speculation")) != t.get("speculation"):
            raise SystemExit(f"sample {i}: resolved speculation mode changed")
        if len(t["ids"]) != args.max_new:
            raise SystemExit(f"sample {i}: expected {args.max_new} emitted ids, got {len(t['ids'])}")
        h = hashlib.sha256(proc.stdout).hexdigest()
        if ids_by_arm.setdefault(arm["name"], h) != h:
            raise SystemExit(f"sample {i}: {arm['name']} ids changed between samples")
        d = t["decode_forward_ms"]
        steady = d[1:] or d
        peaks = {}
        if args.sample_vram:
            for row in vram.read_text().splitlines():
                gpu, mib = map(int, row.split(","))
                peaks[gpu] = max(peaks.get(gpu, 0), mib)
            if set(peaks) != {0, 1}:
                raise SystemExit(f"sample {i}: missing VRAM samples for one or both GPUs")
        r = dict(sample=i, arm=arm["name"], first_forward_ms=t["prompt_forward_ms"][0],
                 first_decode_ms=d[0] if d else None, median_ms=statistics.median(steady) if steady else None,
                 p10_ms=q(steady, 0.1) if steady else None, p90_ms=q(steady, 0.9) if steady else None,
                 emitted_tps=t["max_new"] / t["decode_wall_s"] if t["max_new"] else None,
                 ttft_ms=t["ttft_ms"], prompt_ms=sum(t["prompt_forward_ms"]),
                 enqueue_ms=statistics.median(t["enqueue_ms"]) if t["enqueue_ms"] else None,
                 argmax_ms=statistics.median(t["argmax_ms"]) if t["argmax_ms"] else None, ids_sha256=h,
                 peak_vram_mib=peaks)
        print(json.dumps(r), file=out, flush=True)
        print(f"{i:2} {arm['name']:>10}: ttft {r['ttft_ms']:.1f} ms  emitted {r['emitted_tps']} t/s  "
              f"ids {h[:8]}  sampled peak MiB {peaks}", flush=True)
        results.append(r)
config["engine_settings"] = settings
config["speculation"] = speculation
(run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
summary = dict(ids=ids_by_arm, arms={})
for arm in arms:
    rs = [r for r in results if r["arm"] == arm["name"]]
    metrics = ("median_ms", "p90_ms", "first_forward_ms", "first_decode_ms", "emitted_tps", "ttft_ms", "prompt_ms", "argmax_ms")
    summary["arms"][arm["name"]] = {
        k: statistics.median(values) if (values := [r[k] for r in rs if r[k] is not None]) else None
        for k in metrics
    }
if len(arms) >= 2:
    for cand in arms[1:]:
        b = [r for r in results if r["arm"] == arms[0]["name"]]
        c = [r for r in results if r["arm"] == cand["name"]]
        diffs = [y["median_ms"] - x["median_ms"] for x, y in zip(b, c) if x["median_ms"] is not None and y["median_ms"] is not None]
        tdiffs = [y["ttft_ms"] - x["ttft_ms"] for x, y in zip(b, c)]
        wdiffs = [y["emitted_tps"] - x["emitted_tps"] for x, y in zip(b, c) if x["emitted_tps"] is not None and y["emitted_tps"] is not None]
        summary[f"{cand['name']}_minus_{arms[0]['name']}"] = dict(median_ms_pairs=diffs, emitted_tps_pairs=wdiffs, ttft_ms_pairs=tdiffs,
                                                                  all_pairs_faster=bool(diffs) and all(x < 0 for x in diffs))
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
if len(set(ids_by_arm.values())) > 1 and not args.allow_id_mismatch:
    raise SystemExit("arms emitted different ids")
