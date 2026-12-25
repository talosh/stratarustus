#!/usr/bin/env python3
"""ab_table.py DIR: one line per variant from chonk.py's VARIANT-rN.json files (each round's value, then the mean)."""
import collections, json, re, sys
from pathlib import Path
v = collections.defaultdict(dict)
for p in sorted(Path(sys.argv[1]).glob("*-r*.json")):
    m = re.fullmatch(r"(.+)-r(\d+)", p.stem); v[m[1]][int(m[2])] = json.loads(p.read_text())
def row(name, f):
    x = [f(r) for _, r in sorted(v[name].items())]; x = [a for a in x if a is not None]
    return f"{sum(x)/len(x):8.1f} ({' / '.join(f'{a:.1f}' for a in x)})" if x else "       -"
ref = next(iter(v))
print("variant    replies t/s | prompt 4K | prompt 16K | reply after 16K | hit % | same tokens as", ref)
for n in v:
    same = [all(r["gen"][k].get("ids") == v[ref][min(v[ref])]["gen"][k].get("ids") for k in r["gen"]) for r in v[n].values()]
    pf = lambda s, k: (lambda r: r["prefill"].get(s, {}).get(k))
    print(f"{n:8s}", row(n, lambda r: r.get("decode_mean_tps")), "|", row(n, pf("4096", "tps")), "|", row(n, pf("16384", "tps")), "|", row(n, pf("16384", "decode_tps")), "|",
          row(n, lambda r: 100 * sum(g["expert_hit"] for g in r["gen"].values() if "expert_hit" in g) / max(1, sum("expert_hit" in g for g in r["gen"].values()))), "|", same)
