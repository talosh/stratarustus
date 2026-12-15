#!/usr/bin/env python3
"""`bench/prec/ps.sh report`: writes the P5000 results into the PS rows and the PP-20 row of EXPERIMENTS.md and prints the
report for the owner.
Standard library only; safe to run again (it replaces its own text). usage: ps_report.py <bench/runs/ps>"""
import csv
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = sys.argv[1]
LEDGER = "EXPERIMENTS.md"
ROWS = {"PS-1": "WM_GR_UPC=8", "PS-2": "WM_MMQ_DUAL=8", "PS-4": "WM_ROLL=1", "PS-5": "WM_MOE_DP2=1"}
MODES = {"split": "x2", "int8": "i8", "x2f": "x2f"}


def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""


kern = {m: {r["switch"]: r for r in csv.DictReader(read(f"{ROOT}/kernels/pick-{f}.tsv").splitlines(), delimiter="\t")} for m, f in MODES.items()}
engine = dict(re.findall(r"^>>> (\w+): (.*)$", read(f"{ROOT}/engine/verdict.txt"), re.M))
loops = read(f"{ROOT}/loops/verdict.txt")
loop_v = dict(re.findall(r"^>>> ([\w ()]+?): (.*)$", loops, re.M))   # "model (exact)", "int8", "split" -> text
tested = {m: read(f"{ROOT}/engine/{m}/switches.txt").strip() for m in MODES}
if not any(kern.values()):
    print(f"no results in {ROOT}/kernels: nothing to report")
    print("\nNEXT: STOP. Run step 4 first.")
    sys.exit(0)

card = read(f"{ROOT}/kernels/verdict.txt").split("\n")[0].split(",")[0]
if "P5000" not in card:
    print(f"the results in {ROOT}/kernels were measured on '{card}', not on a P5000: the ledger stays as it is")
    print("\nNEXT: STOP. Tell the owner that the kernel test did not run on a P5000.")
    sys.exit(0)


def wins(r):
    return "WINNER" in r["verdict"].upper()


def result(sw):
    k = []
    for m in MODES:
        r = kern[m].get(sw)
        if r:
            sizes = ", ".join(f"{c[6:]} rows x{float(v):.3f}" for c, v in r.items() if c.startswith("ratio_") and v)
            k.append(f"{m} x{float(r['ratio']):.3f} ({sizes}; {r['verdict'].strip('* ').lower()})")
    e = [f"{m} [{tested[m]}] {engine[m].replace('*** ', '').replace(' ***', '')}" for m in MODES if m in engine and tested[m]]
    return f"**P5000**: kernel time new / old: {'; '.join(k)}. Engine: {'; '.join(e) or 'not run'} (`{ROOT}/`)"


def decision(sw):
    out = []
    for m in ("split", "int8"):
        r = kern[m].get(sw)
        if not r:
            continue
        said = engine.get(m, "")
        used = sw in tested[m] or (sw != "WM_ROLL=1" and "WM_PS=1" in tested[m])
        out.append(f"{m} " + ("off (no gain in the kernels)" if not used and not wins(r) else "not tested in the engine" if not said or not used
                              else "keep" if "KEEP" in said else "STOP" if "STOP" in said else "off (no gain in the engine)" if "NO GAIN" in said else "unclear, off"))
    return f"**P5000:** {', '.join(out)}; opt-in, production is the owner's decision"


def loop_result():
    parts = [f"{k} {v}" for k, v in loop_v.items() if not k.startswith("model")]
    own = [ln.strip() for ln in loops.split("\n") if ln.startswith(("loop-s: inside", "loop-s: leaving", "exit-s:"))]
    model = next((v for k, v in loop_v.items() if k.startswith("model")), "no reference")
    return (f"**P5000:** loop odds against exact: {'; '.join(parts) or 'no setting ran'}. Exact ({model}): "
            f"{' / '.join(own)} (`{ROOT}/loops/`)")


lines = open(LEDGER, encoding="utf-8").read().split("\n")
done = []
for i, line in enumerate(lines):
    tag = line.split("|")[1].strip() if line.startswith("| PS-") else ""
    if tag not in ROWS:
        continue
    new, n = re.subn(r"\*pending P5000\*|\*\*P5000\*\*: kernel time.*?\(`" + re.escape(ROOT) + r"/`\)", lambda _: result(ROWS[tag]), line, count=1)
    head, last = new.rstrip().removesuffix("|").rstrip().rsplit(" | ", 1)
    if n and (last.startswith("*Pending*") or last.startswith("**P5000:**")):
        lines[i] = f"{head} | {decision(ROWS[tag])} |"
        done.append(tag)
for i, line in enumerate(lines):
    if not (line.startswith("| PP-20 |") and loop_v):
        continue
    new, n = re.subn(r"\*pending P5000\*|\*\*P5000:\*\* loop odds.*?\(`" + re.escape(ROOT) + r"/loops/`\)", lambda _: loop_result(), line, count=1)
    head, last = new.rstrip().removesuffix("|").rstrip().rsplit(" | ", 1)
    if n and (last.startswith("*Pending*") or last.startswith("**P5000:**")):
        said = [f"{k} {v.split(' (')[0].lower()}" for k, v in loop_v.items() if not k.startswith("model")]
        lines[i] = f"{head} | **P5000:** {', '.join(said)}; what follows is the owner's decision |"
        done.append("PP-20")
open(LEDGER, "w", encoding="utf-8").write("\n".join(lines))

try:
    up = urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5).status > 0
except urllib.error.HTTPError:
    up = True  # it answers, if only with an error page
except OSError:
    up = False

print("----- report for the owner: copy from here -----")
print("Prompt-speed switches, measured on the P5000")
for m in ("split", "int8"):
    print(f"\nKernels alone, {m}:")
    for sw, r in kern[m].items():
        pct = f", prompt speed about {float(r['prompt_speed_pct']):+.1f}%" if r.get("prompt_speed_pct") else ""
        print(f"  {sw:<27} {r['verdict'].strip('* ').lower():<22} time x{float(r['ratio']):.3f}{pct}")
print("\nLoop check (PP-20: the owner's thinking loop replayed; does int8 or split change the chance of ending the thinking?):")
print("\n".join("  " + x for x in loops.split("\n") if x.startswith((">>>", "loop-s:", "exit-s:", "loopexit-s:", "loop-8k:", "loop-32k:")))
      if loop_v else "  not run")
print("\nWhole engine:")
print("\n".join("  " + x for x in read(f"{ROOT}/engine/verdict.txt").strip().split("\n")) if engine else "  not run")
branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"\nProduction: {'the server on :8080 answers' if up else 'THE SERVER ON :8080 DOES NOT ANSWER'}")
print(f"Results: branch {branch}, {ROOT}/ and the rows {', '.join(done) or '(none filled in!)'} of {LEDGER}")
print("Your decision: use the KEEP switches in production? Nothing was installed.")
if loop_v and any("LOOPING" in v for v in loop_v.values()):
    print("Note: a setting TILTS TOWARD LOOPING in the loop check (details: bench/runs/ps/loops/verdict.txt).")
print("----- to here -----")
if not up:
    print("\nNEXT: STOP. Production does not answer. Do step 7, then run this step again.")
    sys.exit(0)
if len([d for d in done if d in ROWS]) != len(ROWS) or (loop_v and "PP-20" not in done):
    print(f"\nNEXT: STOP. Only {done} of {list(ROWS) + (['PP-20'] if loop_v else [])} could be filled in in {LEDGER}. Tell the owner.")
    sys.exit(0)
print("\nNEXT: commit and push (the commands of step 8), then send the report above to the owner (step 9).")
