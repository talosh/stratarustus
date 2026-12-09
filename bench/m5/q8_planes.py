"""Two-card greedy decode A/B for planar Q8 kernels. Run from the repository root after a release build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model_dir", type=Path)
parser.add_argument("run_dir", type=Path)
parser.add_argument("--baseline-exe", type=Path,
                    help="compare this release binary with target/release/strata-wm, using planes in both arms")
args = parser.parse_args()
run = args.run_dir
raw = run / "raw"
raw.mkdir(parents=True, exist_ok=True)
exe = Path("target/release/strata-wm")
models = ["trunk40-UD-Q6_K_XL.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]
prompt = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369]
n = 128
cmd = ["generate", "--gpus", "0,1", "--split", "21", "--tokens",
       ",".join(map(str, prompt)), "--max-new", str(n)]
order = [0, 1, 1, 0, 0, 1, 1, 0]
binaries = [args.baseline_exe or exe, exe]
layouts = [int(args.baseline_exe is not None), 1]
config = dict(command=cmd + models,
              arms=[dict(binary=str(b), binary_sha256=hashlib.sha256(b.read_bytes()).hexdigest(),
                         WM_Q8_PLANES=pl) for b, pl in zip(binaries, layouts)],
              model_bytes=[(args.model_dir / m).stat().st_size for m in models],
              device="2x Quadro P5000", cuda_arch="sm_61", host_cpu_target="westmere",
              sampling="greedy, T=1, no MTP", context_capacity=2048,
              arm_order=order, metric="128 tokens / wall seconds including host argmax")
expected = None
with (run / "decode.jsonl").open("x") as results:
    (run / "decode-config.json").write_text(json.dumps(config, indent=2) + "\n")
    for i, arm in enumerate(order):
        planes = layouts[arm]
        smi = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        ctl = subprocess.check_output(["llama-ctl", "status"], text=True, stderr=subprocess.STDOUT)
        (raw / f"preflight-{i}.txt").write_text(smi + ctl)
        if smi.strip() or not re.search(r"^selected:\s+off\b", ctl, re.M):
            raise SystemExit("Shared GPU busy; see preflight file")
        proc = subprocess.run([str(binaries[arm])] + cmd + [str(args.model_dir / m) for m in models],
                              env={**os.environ, "WM_Q8_PLANES": str(planes)}, capture_output=True)
        (raw / f"decode-{i}.stderr").write_bytes(proc.stderr)
        (raw / f"decode-{i}.ids").write_bytes(proc.stdout)
        proc.check_returncode()
        if len(proc.stdout.strip().split(b",")) != n or (expected is not None and proc.stdout != expected):
            raise SystemExit(f"Token mismatch at sample {i}")
        expected = proc.stdout
        line = proc.stderr.decode()
        wall = float(re.search(r"greedy decode wall: ([\d.]+) s", line)[1])
        med, p90 = map(float, re.search(r"median ([\d.]+) ms/token .*p90 ([\d.]+) ms", line).groups())
        result = dict(sample=i, arm=arm, planes=planes, wall_s=wall, tokens_s=n / wall,
                      median_forward_ms=med, p90_forward_ms=p90,
                      load_s=float(re.search(r"loaded in ([\d.]+) s", line)[1]),
                      ids_sha256=hashlib.sha256(proc.stdout).hexdigest())
        print(json.dumps(result), file=results, flush=True)
        print(f"{i+1}/{len(order)} arm={arm} WM_Q8_PLANES={planes} {n / wall:.2f} tokens/s", flush=True)
