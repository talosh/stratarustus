#!/usr/bin/env bash
# one after the other on cards 1 and 2: NemoChonk against the CPU reference, the server's checks, Qwen4's tokens against the recorded ones
N=/nvme/strata-nemochonk; cd /nvme/stratarustus-nemo; O=$N/logs/validate; rm -f $O.*
NEMO_BIN=bin/nemo_run.copy IDS=${IDS:-agent1} $N/bin/agent.sh --check ${CHECK:-30} > $O.check 2>&1; echo "exit $?" >> $O.check
python3 bench/nemochonk/serve_check.py > $O.serve 2>&1; echo "exit $?" >> $O.serve
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 python3 - > $O.qwen 2>&1 <<'PY'
import json, sys
sys.path.insert(0, "bench/serve")
import ids_ab
D = "/nvme/stratarustus-data/models/qwen4-35b-a3b"; N = "/nvme/strata-nemochonk"
r = ids_ab.run(__import__("os").environ.get("SERVE_BIN", N + "/target/release/strata-wm"), D + "/trunk40-UD-Q6_K_XL.gguf", D + "/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", 98304, "", N + "/runs/qwen-ids/final.log")
old = json.load(open(N + "/runs/qwen-ids/ids.json"))["old"]
print({k: r.get(k) == v for k, v in old.items()}, "ALL SAME" if r == old else "DIFFERENT")
PY
echo "exit $?" >> $O.qwen; echo END > $O.end
