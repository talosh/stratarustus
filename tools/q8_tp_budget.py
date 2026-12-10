#!/usr/bin/env python3
"""Plan native Qwen4 Q8 tensor placement for two cards at 2K context."""

import argparse
import json
from collections import Counter
from math import prod
from pathlib import Path

from gguf_inventory import read

MIB = 1 << 20
EXPERTS = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}
ROW_SHARDS = {
    "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate",
    "ssm_conv1d", "ssm_beta", "ssm_alpha", "ffn_gate_shexp", "ffn_up_shexp", "output",
}
COL_SHARDS = {"attn_output", "ssm_a", "ssm_dt", "ssm_out", "ffn_down_shexp"}
REPLICAS = {
    "attn_k_norm", "attn_q_norm", "ssm_norm", "ffn_gate_inp", "ffn_gate_inp_shexp",
    "ple_conv1d", "ple_key", "ple_value", "ple_norm_conv", "ple_norm_key", "ple_norm_query",
    "hc_attn_down", "hc_attn_inject", "hc_attn_norm", "hc_attn_up",
    "hc_ffn_down", "hc_ffn_inject", "hc_ffn_norm", "hc_ffn_up",
    "output_hc_down", "output_hc_norm", "output_hc_up",
}
HOST = {"token_embd", "per_layer_token_embd"}
INDEXER = {"indexer.k_norm", "indexer.k_proj", "indexer.q_norm", "indexer.q_proj"}


def placements(inventory, source):
    for tensor in inventory["tensors"]:
        name = tensor["name"]
        stem = name.split(".", 2)[2] if name.startswith("blk.") else name
        stem = stem.removesuffix(".weight").removesuffix(".bias")
        shape = tensor["shape"]
        elements = prod(shape)
        disk_type = tensor["type"]
        if disk_type == "Q8_0" and shape[0] % 32 == 0:
            disk_bytes = elements // 32 * 34
        elif disk_type in {"F32", "F16", "BF16"}:
            disk_bytes = elements * (4 if disk_type == "F32" else 2)
        else:
            raise ValueError(f"{name}: unsupported type or block shape {disk_type} {shape}")
        if not 0 < disk_bytes <= tensor["bytes"]:
            raise ValueError(f"{name}: invalid tensor payload size")

        runtime_type = disk_type
        runtime_bytes = disk_bytes
        if stem in EXPERTS:
            expected = [512, 2048, 256] if stem == "ffn_down_exps" else [2048, 512, 256]
            if shape != expected or disk_type != "Q8_0":
                raise ValueError(f"{name}: expected Q8_0 with shape {expected}")
            placement = "expert_columns" if stem == "ffn_down_exps" else "expert_rows"
        elif stem in ROW_SHARDS:
            placement = "rows"
        elif stem in COL_SHARDS:
            placement = "columns"
        elif stem in REPLICAS:
            placement = "replicated"
            if stem == "ple_conv1d" and disk_type == "F16":
                runtime_type, runtime_bytes = "F32", elements * 4
        elif stem in HOST:
            placement = "host"
        elif stem in INDEXER:
            placement = "deferred_indexer"
        else:
            raise ValueError(f"{name}: missing placement rule")

        if placement in {"rows", "columns", "expert_rows", "expert_columns"}:
            axis = 0 if placement.endswith("columns") else 1
            divisor = 64 if disk_type == "Q8_0" and axis == 0 else 2
            if shape[axis] % divisor:
                raise ValueError(f"{name}: tensor cannot be evenly split on axis {axis}")
            card_bytes = runtime_bytes // 2
        elif placement == "replicated":
            # E044 appends a shared gate row to each router and also keeps
            # the standalone row for calls that use it.
            card_bytes = runtime_bytes * (2 if stem == "ffn_gate_inp_shexp" else 1)
        else:
            card_bytes = 0

        yield {
            "name": name,
            "source": source,
            "shape": shape,
            "disk_type": disk_type,
            "file_offset": inventory["data_offset"] + tensor["offset"],
            "disk_payload_bytes": disk_bytes,
            "runtime_type": runtime_type,
            "placement": placement,
            "card_bytes_if_fully_resident": [card_bytes, card_bytes],
            "duplicate_bytes": 2 * card_bytes - runtime_bytes if placement == "replicated" else 0,
        }


def budget(trunk, ple, vram_mib, reserve_mib):
    tensors = list(placements(trunk, "trunk")) + list(placements(ple, "ple"))
    names = {t["name"] for t in tensors}
    expected_experts = {f"blk.{layer}.{stem}.weight" for layer in range(40) for stem in EXPERTS}
    if (len(tensors) != 1022 or len(names) != 1022 or not expected_experts <= names
            or [t["name"] for t in ple["tensors"]] != ["per_layer_token_embd.weight"]):
        raise ValueError("expected the 40-layer Q8 trunk and its separate Q8_0 PLE file")
    if any(t["disk_type"] != "Q8_0" for t in tensors if t["placement"] == "host"):
        raise ValueError("expected Q8_0 embeddings")

    counts = Counter(t["placement"] for t in tensors)
    sums = Counter()
    for t in tensors:
        sums[t["placement"]] += t["card_bytes_if_fully_resident"][0]
    dense = sums["rows"] + sums["columns"] + sums["replicated"]
    expert_pairs = len(expected_experts) // len(EXPERTS) * 256
    all_experts = sums["expert_rows"] + sums["expert_columns"]
    slot = all_experts // expert_pairs

    # Existing TP's 10 attention layers, 30 GDN layers and one PLE layer.
    # Model eight optional GDN banks per layer separately from the live state.
    state = {
        "fp32_kv": 10 * 2 * 2048 * 256 * 4,
        "attention_scratch": 10 * (8 * 8 * 256 + 1) * 4,
        "gdn_live": 30 * (4 * 4096 + 16 * 128 * 128) * 4,
        "gdn_window_banks": 30 * 8 * (3 * 4096 + 16 * 128 * 128) * 4,
        "ple_state": (18 * 8192 + 1) * 4,
        "one_demand_fetch_slot": slot,
    }
    cards = []
    for vram, reserve in zip(vram_mib, reserve_mib):
        free_for_experts = (vram - reserve) * MIB - dense - sum(state.values())
        cards.append({
            "total_bytes": vram * MIB,
            "unmeasured_reserve_bytes": reserve * MIB,
            "available_for_resident_expert_bytes": free_for_experts,
            "resident_shard_limit": min(expert_pairs, max(0, free_for_experts // slot)),
        })
    paired = min(card["resident_shard_limit"] for card in cards)
    return {
        "layout": "planned native Q8 TP, FP32 KV at 2048, MTP off",
        "trunk": Path(trunk["file"]).name,
        "ple": Path(ple["file"]).name,
        "tensor_counts": dict(counts),
        "dense_bytes_per_card": dense,
        "host_embedding_payload_bytes": sum(t["disk_payload_bytes"] for t in tensors if t["placement"] == "host"),
        "state_bytes_per_card": state,
        "bytes_per_expert_shard": slot,
        "total_experts": expert_pairs,
        "cards": cards,
        "paired_resident_expert_limit": paired,
        "expert_pairs_requiring_fallback": expert_pairs - paired,
        "tensors": tensors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vram-mib", type=int, nargs=2, default=[16266, 16266],
                        help="per-card total from the P5000 hardware run (default: 16266 each)")
    parser.add_argument("--reserve-mib", type=int, nargs=2, default=[512, 512],
                        help="per-card allowance for driver, CUDA graphs and other scratch (default: 512 each, assumed)")
    args = parser.parse_args()
    if min(args.vram_mib) <= 0 or min(args.reserve_mib) < 0:
        parser.error("VRAM must be positive and reserves must be nonnegative")
    try:
        result = budget(read(args.trunk), read(args.ple), args.vram_mib, args.reserve_mib)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['paired_resident_expert_limit']} of {result['total_experts']} paired experts fit "
          f"under the stated budget. Manifest saved to {args.output}.")


if __name__ == "__main__":
    main()
