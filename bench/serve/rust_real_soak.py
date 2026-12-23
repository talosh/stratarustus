#!/usr/bin/env python3
"""G4 on the real engine: the Rust server with seamless compaction on, soaked by bench/serve/seamless_soak.py.

Stops production (`llama-ctl use off`; run it only when the owner allows it), starts the Rust server on the real engine on its staging
port, runs the soak against it for --minutes, copies the server's seamless log, journal and records next to the soak's results, and always
restores production. The compaction thresholds are smaller than production's, so a short run compacts several times.

    python3 bench/serve/rust_real_soak.py --out bench/runs/rust-server/g4/real-1 --minutes 25
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rust_real_gate as g  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--work", required=True, help="server logs and seamless state (kept out of the repo)")
ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--start", default="24576")
ap.add_argument("--retain", default="8192")
ap.add_argument("--min-gap", default="45")
ap.add_argument("--task", action="store_true", help="the soak's agent mode (one user message, then tool calls)")
ap.add_argument("--think", action="store_true")
ap.add_argument("--docs-only", action="store_true", help="filler from the docs only (see seamless_soak.py)")
ap.add_argument("--arm", default="rust", choices=("rust", "python"), help="which server to soak (python: the staging install of the same server code, for the baseline)")
ap.add_argument("--pictures", action="store_true", help="vision on in the arm (as production runs)")
ap.add_argument("--keep-production-down", action="store_true")
a = ap.parse_args()
out, work = Path(a.out), Path(a.work)
out.mkdir(parents=True, exist_ok=True)

os.environ.update({"STRATA_SEAMLESS": "opt-in", "STRATA_SEAMLESS_START": a.start, "STRATA_SEAMLESS_RETAIN": a.retain,
                   "STRATA_SEAMLESS_MIN_GAP_S": a.min_gap})
status = g.sh(["sudo", "-n", "llama-ctl", "status"]).stdout
g.log("llama-ctl: " + (status.splitlines()[0] if status else "no output"))
was_up = g.is_up("http://127.0.0.1:8080/health")      # false when production is down already (a harness ran before with --keep-production-down): not ours to restore
arm = None
try:
    if was_up:
        g.log("stopping production")
        g.sh(["sudo", "-n", "llama-ctl", "use", "off"])
    if not g.wait_gpus_free(180):
        raise SystemExit("GPUs not free after stopping production")
    g.PICTURES = a.pictures
    arm = g.Arm(a.arm, work / a.arm)
    g.log(f"{a.arm} arm healthy after {arm.start()} s")
    soak = [sys.executable, str(HERE / "seamless_soak.py"), "--url", arm.base, "--hours", str(a.minutes / 60), "--out", str(out / "soak"),
            "--other-every-s", "120"] + (["--task"] if a.task else []) + (["--think"] if a.think else []) + (["--docs-only"] if a.docs_only else [])
    g.log("soak: " + " ".join(soak[2:]))
    r = subprocess.run(soak, env=dict(os.environ, SOAK_API_KEY=g.KEY), capture_output=True, text=True)
    (out / "soak.out").write_text(r.stdout + r.stderr)
    print((r.stdout + r.stderr)[-3000:])
    status = g.http("GET", arm.base + "/v1/seamless", timeout=10)
    (out / "seamless-status.json").write_text(json.dumps(status[1] if len(status) > 1 else status, indent=1, default=str))
finally:
    if arm is not None:
        arm.stop()
        log = work / a.arm / "server.log"
        if log.exists():
            (out / "seamless.log").write_text("".join(l for l in open(log, errors="replace") if "[seamless]" in l or "panick" in l))
        for f in ("journal.jsonl", "records.json"):
            if (work / a.arm / "seamless" / f).exists():
                shutil.copy(work / a.arm / "seamless" / f, out / f)
    if was_up and not a.keep_production_down:
        g.log("restoring production")
        g.log(g.sh(["sudo", "-n", "llama-ctl", "use", "144k", "q6"]).stdout[-300:])
        g.log(f"production health: {g.wait_health('http://127.0.0.1:8080', 600)}")
