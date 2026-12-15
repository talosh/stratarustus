#!/usr/bin/env python3
"""Per-tensor inventory of GGUF files (M0.4). Offline tool; reads headers only.

usage: python3 -I tools/gguf_inventory.py OUT.json FILE.gguf [FILE.gguf ...]

Tensor byte sizes come from the gaps between data offsets, so ggml types
missing from TYPES still get correct sizes. Prints a summary per file:
bytes by tensor class x quant type, and bytes per layer. OUT.json holds
every tensor (name, shape, type, bytes) and the scalar metadata.
"""
import json, os, re, struct, sys
from collections import defaultdict

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
         10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
         17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
         30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# GGUF metadata value types
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class R:
    def __init__(self, f): self.f = f
    def u32(self): return struct.unpack("<I", self.f.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.f.read(8))[0]
    def s(self): return self.f.read(self.u64()).decode("utf-8", "replace")
    def val(self, t):
        if t in SCALAR:
            fmt = SCALAR[t]; return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if t == 8: return self.s()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et in SCALAR and n > 64:          # big arrays (token tables): skip, record length
                self.f.seek(struct.calcsize(SCALAR[et]) * n, 1); return f"<array {n}>"
            if et == 8 and n > 64:
                for _ in range(n): self.f.seek(self.u64(), 1)
                return f"<string array {n}>"
            return [self.val(et) for _ in range(n)]
        raise ValueError(f"unknown metadata type {t}")


def classify(name):
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    if not m: return None, name.rsplit(".", 1)[0]
    rest = m.group(2).rsplit(".", 1)[0]
    if "_exps" in rest: cls = "routed_experts"
    elif "_shexp" in rest or "shared" in rest: cls = "shared_expert"
    elif rest.startswith(("attn", "ssm", "linear_attn")) or "attn" in rest: cls = "attention/recurrent"
    elif "gate_inp" in rest or "router" in rest: cls = "router"
    elif "norm" in rest: cls = "norms"
    else: cls = "other:" + rest
    return int(m.group(1)), cls


def read(path):
    with open(path, "rb") as f:
        r = R(f)
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver, nt, nkv = r.u32(), r.u64(), r.u64()
        meta = {}
        for _ in range(nkv):
            k = r.s(); meta[k] = r.val(r.u32())
        tensors = []
        for _ in range(nt):
            name = r.s(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
            t = r.u32(); off = r.u64()
            tensors.append({"name": name, "shape": dims, "type": TYPES.get(t, f"type{t}"), "offset": off})
        align = meta.get("general.alignment", 32)
        data = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(tensors, key=lambda x: x["offset"])
    for a, b in zip(order, order[1:] + [None]):
        a["bytes"] = (b["offset"] if b else size - data) - a["offset"]
    return {"file": path, "gguf_version": ver, "size": size, "data_offset": data, "tensor_count": nt,
            "meta": {k: v for k, v in meta.items() if not (isinstance(v, str) and v.startswith("<"))},
            "tensors": tensors}


def summary(inv):
    by = defaultdict(int); per_layer = defaultdict(lambda: defaultdict(int))
    for t in inv["tensors"]:
        layer, cls = classify(t["name"])
        by[(cls, t["type"])] += t["bytes"]
        if layer is not None: per_layer[layer][cls] += t["bytes"]
    G = 1e9
    print(f"\n== {os.path.basename(inv['file'])}: {inv['size']/G:.2f} GB, {inv['tensor_count']} tensors, "
          f"arch={inv['meta'].get('general.architecture')}")
    for (cls, ty), b in sorted(by.items(), key=lambda x: -x[1]):
        print(f"  {cls:24s} {ty:8s} {b/G:8.3f} GB")
    if per_layer:
        ls = sorted(per_layer)
        tot = [sum(per_layer[l].values()) for l in ls]
        print(f"  layers {ls[0]}..{ls[-1]}: per-layer bytes min {min(tot)/G:.3f} / max {max(tot)/G:.3f} GB")


if __name__ == "__main__":
    # OUT comes first: `gguf_inventory.py model.gguf` once truncated a downloaded shard to "[]"
    if len(sys.argv) < 3 or sys.argv[1].lower().endswith(".gguf"):
        sys.exit("usage: gguf_inventory.py OUT.json FILE.gguf [FILE.gguf ...]  (OUT must not be a .gguf)")
    out, files = sys.argv[1], sys.argv[2:]
    invs = [read(p) for p in files]
    for inv in invs: summary(inv)
    json.dump(invs, open(out, "w"), indent=1, default=str)
    print(f"\nwrote {out}")
