#!/usr/bin/env bash
# M1 flag A/B on the reference engine: alternates arms A B A B (one server per block) on the decode cases.
# usage: bench/m1/arms.sh <exp-id> <base-config> <arm-name>=<json-patch> ...
#   json-patch: python dict merged into the config, plus "args_set": {"--flag": "value" | null} to set/remove args
#   e.g. bench/m1/arms.sh e013 bench/configs/ref-q6-2x.json base='{}' spec4='{"args_set":{"--spec":"4","--spec-min-p":"0.5"}}'
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=upstream/.venv/bin/python
ID=$1; BASE=$2; shift 2
R=bench/runs/m1-$ID-$(date +%Y%m%d); mkdir -p $R/configs
CASES=${CASES:-'decode512$|decode2048|decode512@32k|code|reason|json'}
BLOCKS=${BLOCKS:-2}
for a in "$@"; do
  name=${a%%=*}; patch=${a#*=}
  $PY - "$BASE" "$patch" > $R/configs/$name.json <<'PYEOF'
import json, sys
import os; c = json.loads(os.path.expandvars(open(sys.argv[1]).read())); p = json.loads(sys.argv[2])
for k, v in p.pop("args_set", {}).items():
    a = c["args"]
    if k in a:
        i = a.index(k)
        has_val = i + 1 < len(a) and not a[i + 1].startswith("--")
        del a[i:i + (2 if has_val else 1)]
    if v is not None:
        a += [k] if v == "" else [k, v]
env = p.pop("env", {}); c.setdefault("env", {}).update(env)
c.update(p); print(json.dumps(c, indent=1))
PYEOF
done
for b in $(seq 1 $BLOCKS); do
  for a in "$@"; do
    name=${a%%=*}
    echo "== block $b arm $name"
    $PY bench/ref/run.py --config $R/configs/$name.json --suite suite --cases "$CASES" --reps 1 --out $R/$name-b$b
  done
done
echo $R
