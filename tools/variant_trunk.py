#!/usr/bin/env python3
"""Build the engine's trunk file from a llama.cpp-layout Qwen4-35B-A3B GGUF (shard 1) of a fine-tuned / abliterated variant.

  variant_trunk.py --src <shard1.gguf> --out <trunk40-....gguf>
                   [--lora <output-adapter.gguf> --head-bf16 <lm_head.bf16>]
                   [--requant <target/release/examples/variant_quant>]

1. The trunk view of upstream's tools/qwen4_split_gguf.py (its `merged_splits`): merged tensors cut into byte-exact
   row slices, MTP block and PLE table left out. This is all a UD-Q6_K_XL build needs.
2. --requant: routed experts stored as Q8_0 become Q6_K (the two-card engine takes Q6_K experts only). Lossy: the
   relative rms error of each tensor is printed and recorded in the metadata.
3. `ple_key` / `ple_value` stored as Q8_0 are widened to F32 (exact): the engine's chunked prefill takes them as F32 or
   BF16 and otherwise falls back, silently, to the slow window path.
4. --lora: an adapter on `output.weight` alone is merged into the head: BF16 head + alpha / rank * B A, then Q8_0. The
   BF16 head must reproduce the file's own output.weight byte for byte without the adapter, or the tool stops.

Needs numpy and upstream's checkout (STRATA_UPSTREAM, default <repo>/upstream/strata).
"""
import argparse, os, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
UP = Path(os.environ.get("STRATA_UPSTREAM", REPO / "upstream/strata")) / "terminal/tools"
sys.path.insert(0, str(UP))
import qwen4_split_gguf as split  # noqa: E402
gguf = split.gguf
Q = gguf.GGMLQuantizationType
EXPERTS = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")

PLE_PROJ = re.compile(r"^blk\.\d+\.ple_(key|value)\.weight$")


def dequant_q8_0(t):
    k, rows = (int(v) for v in t.shape)
    b = np.ascontiguousarray(t.data).reshape(rows, k // 32, 34)
    d = b[..., :2].copy().view("<f2").astype(np.float32)
    return (d * b[..., 2:].view(np.int8)).reshape(rows, k)


def q8_0(x):
    """ggml quantize_row_q8_0_ref on an (n, 32m) f32 array -> bytes (n, 34m)."""
    n, k = x.shape
    b = x.reshape(n, k // 32, 32)
    d = np.abs(b).max(-1) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    v = b * inv[..., None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)  # roundf: halves away from zero
    out = np.empty((n, k // 32, 34), np.uint8)
    out[..., :2] = d.astype("<f2")[..., None].view(np.uint8)
    out[..., 2:] = q.view(np.uint8)
    return out.reshape(n, -1)


def merged_head(t, lora, bf16):
    """Q8_0 bytes of the head with the adapter merged; checks the BF16 source against the file's own head first."""
    r = gguf.GGUFReader(lora)
    kv = {k: f.contents() for k, f in r.fields.items()}
    lt = {x.name: x for x in r.tensors}
    if kv.get("adapter.type") != "lora" or sorted(lt) != ["output.weight.lora_a", "output.weight.lora_b"]:
        sys.exit(f"{lora}: expected a LoRA on output.weight alone, has {sorted(lt)}")
    k, rows = (int(v) for v in t.shape)
    a = np.asarray(lt["output.weight.lora_a"].data).reshape(-1, k).astype(np.float32)
    b = np.asarray(lt["output.weight.lora_b"].data).reshape(rows, -1).astype(np.float32)
    rank = a.shape[0]
    scale = np.float32(float(kv["adapter.lora.alpha"]) / rank)
    if t.tensor_type != Q.Q8_0:
        sys.exit("output.weight is not Q8_0")
    src = np.memmap(bf16, "<u2", "r", shape=(rows, k))
    own = np.asarray(t.data).reshape(rows, -1)
    out = np.empty_like(own)
    d2 = w2 = 0.0
    for i in range(0, rows, 4096):
        w = (np.asarray(src[i:i + 4096]).astype("<u4") << 16).view("<f4")
        if not np.array_equal(q8_0(w), own[i:i + 4096]):
            sys.exit(f"--head-bf16 is not the source of this file's output.weight (rows {i}..)")
        dw = scale * (b[i:i + 4096] @ a)
        out[i:i + 4096] = q8_0(w + dw)
        d2 += float((dw.astype(np.float64) ** 2).sum())
        w2 += float((w.astype(np.float64) ** 2).sum())
    print(f"output.weight: BF16 source verified; adapter rank {rank}, scale {scale:g} merged, |dW| / |W| = {(d2 / w2) ** .5:.5f}, "
          f"{float((out != own).mean()) * 100:.1f}% of bytes changed", flush=True)
    return out


def requant(t, tool, tmp):
    i, o = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    np.asarray(t.data).tofile(i)
    err = float(subprocess.run([tool, "q8-to-q6", i, o], check=True, capture_output=True, text=True).stdout)
    v = np.fromfile(o, np.uint8)
    print(f"{t.name}: Q8_0 -> Q6_K, relative rms error {err:.5f}", flush=True)
    return v.reshape(*[int(x) for x in t.shape[::-1][:-1]], -1), err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("src", "out"):
        ap.add_argument("--" + f, required=True)
    for f in ("lora", "head-bf16", "requant"):
        ap.add_argument("--" + f)
    ap.add_argument("--keep-q8", action="store_true", help="leave Q8_0 experts (CPU reference runs only: the two-card engine refuses them)")
    a = ap.parse_args()
    if bool(a.lora) != bool(a.head_bf16):
        ap.error("--lora and --head-bf16 go together")
    r = gguf.GGUFReader(a.src)
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    if meta.get("general.architecture") != "qwen4exp":
        sys.exit("not a qwen4exp file")
    p = "qwen4exp."
    trunk = int(meta[p + "block_count"]) - int(meta.get(p + "nextn_predict_layers", 0) or 0)
    splits = split.merged_splits(meta)
    w = gguf.GGUFWriter(a.out + ".part", arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith(("GGUF.", "split.")) or key in ("general.architecture", p + "nextn_predict_layers"):
            continue
        val = f.contents()
        if key == p + "block_count":
            val = trunk
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, gguf.GGUFValueType(f.types[0]), gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None)
    n, errs = 0, {}
    tmp = tempfile.TemporaryDirectory(dir=Path(a.out).resolve().parent, prefix=".requant-")
    for t in r.tensors:
        if t.name.startswith(f"blk.{trunk}.") or t.name == "per_layer_token_embd.weight":
            continue
        if t.name in splits:
            rows = int(t.shape[1])
            flat = np.asarray(t.data).reshape(-1).view(np.uint8)
            rb = flat.nbytes // rows
            for name, r0, r1 in splits[t.name]:
                w.add_tensor(name, np.ascontiguousarray(flat[r0 * rb:r1 * rb]).reshape(r1 - r0, rb), raw_dtype=t.tensor_type)
                n += 1
            continue
        data, ty = t.data, t.tensor_type
        if EXPERTS.match(t.name) and ty != Q.Q6_K:
            if a.keep_q8 and ty == Q.Q8_0:
                w.add_tensor(t.name, data, raw_dtype=ty)
                n += 1
                continue
            if ty != Q.Q8_0 or not a.requant:
                sys.exit(f"{t.name} is {ty.name}: the engine takes Q6_K experts (pass --requant for Q8_0)")
            data, errs[t.name] = requant(t, a.requant, tmp.name)
            ty = Q.Q6_K
        elif PLE_PROJ.match(t.name) and ty == Q.Q8_0:
            data, ty = dequant_q8_0(t), Q.F32
            print(f"{t.name}: Q8_0 widened to F32 (same values)", flush=True)
        elif t.name == "output.weight" and a.lora:
            data = merged_head(t, a.lora, a.head_bf16)
        w.add_tensor(t.name, data, raw_dtype=ty)
        n += 1
    S = gguf.GGUFValueType.STRING
    w.add_key_value("stratarustus.variant.source", Path(a.src).name, S)
    if errs:
        w.add_key_value("stratarustus.variant.requant", f"{len(errs)} expert tensors Q8_0 -> Q6_K, max rel rms {max(errs.values()):.5f}", S)
    if a.lora:
        w.add_key_value("stratarustus.variant.lora", f"{Path(a.lora).name} merged into output.weight", S)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.cleanup()
    os.rename(a.out + ".part", a.out)
    print(f"wrote {a.out}: {n} tensors, {len(errs)} requantised, trunk {trunk}")


main()
