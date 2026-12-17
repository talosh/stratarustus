"""Short table from `nvprof --print-gpu-summary --csv --normalized-time-unit ms` output."""
import csv, re, sys

try:
    lines = open(sys.argv[1]).read().splitlines()
except OSError as x:
    sys.exit(f"no nvprof output: {x}")
rows = []
for r in csv.reader(l for l in lines if not l.startswith("==")):
    if len(r) < 8 or r[0] != "GPU activities":
        continue
    name = r[7]
    short = re.sub(r"\(.*", "", name.replace("(anonymous namespace)::", ""))
    short = re.sub(r"^void ", "", short).strip() or name
    rows.append((float(r[2]), int(r[3]), short[:64]))
if not rows:
    print("could not parse the profile; its last lines:")
    print("\n".join(lines[-15:]))
    sys.exit(1)
copies = [x for x in rows if x[2].startswith("[CUDA mem")]
kernels = sorted((x for x in rows if not x[2].startswith("[CUDA mem")), reverse=True)
total = sum(x[0] for x in kernels)
print(f"kernels {total / 1e3:.2f} s in {sum(x[1] for x in kernels)} launches")
for ms, n, name in sorted(copies, reverse=True):
    print(f"copies  {ms / 1e3:.2f} s in {n}: {name}")
print(f"{'ms':>7} {'%':>5} {'calls':>6}  kernel")
for ms, n, name in kernels[:25]:
    print(f"{ms:7.0f} {100 * ms / total:5.1f} {n:6d}  {name}")
rest = kernels[25:]
if rest:
    ms = sum(x[0] for x in rest)
    print(f"{ms:7.0f} {100 * ms / total:5.1f} {sum(x[1] for x in rest):6d}  ({len(rest)} more)")
