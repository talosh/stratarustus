"""trained weights to a GGUF that goes in front of the model's files, where the engine finds its tensors first: export.py WEIGHTS.pt OUT.gguf"""
import sys, struct, numpy as np, torch
sys.path.insert(0, "/nvme/strata-nemochonk/train")
import drafter as d
w = torch.load(sys.argv[1], map_location="cpu"); w = w.get("model", w); T = []
for a, n in d.NAMES.items():
    if a not in w: continue
    v = w[a].float().numpy(); name = f"blk.40.{n}.weight"
    if v.ndim == 1: T.append((name, v.shape[::-1], 0, v.astype(np.float32).tobytes()))
    else:
        b = v.astype(np.float32).view(np.uint32); b = ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype(np.uint16); T.append((name, v.shape[::-1], 30, b.tobytes()))
s = lambda x: struct.pack("<Q", len(x)) + x.encode(); kv = [("general.architecture", "nemochonk"), ("general.type", "adapter"), ("general.name", "NemoChonk Nano drafter, block 40, trained for several steps (stratarustus NM116)")]
o = b"GGUF" + struct.pack("<IQQ", 3, len(T), len(kv)) + b"".join(s(k) + struct.pack("<I", 8) + s(v) for k, v in kv); at = 0
for n, sh, ty, b in T: o += s(n) + struct.pack("<I", len(sh)) + b"".join(struct.pack("<Q", x) for x in sh) + struct.pack("<IQ", ty, at); at += (len(b) + 31) // 32 * 32
o += b"\0" * (-len(o) % 32)
with open(sys.argv[2], "wb") as f:
    f.write(o)
    for _, _, _, b in T: f.write(b + b"\0" * (-len(b) % 32))
print(len(T), "tensors,", at, "bytes")
