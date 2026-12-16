#!/usr/bin/env python3
"""Create an isolated W8A8_DYNAMIC GDN weight overlay for Qwen4-35B-A3B-w4a8.

Non-destructive: never modifies the source checkpoint directory!
Generates a sibling directory where:
  - All untouched files and shards 00007..00017 are zero-copy hardlinks (same filesystem)
    or copied (cross-filesystem).
  - Shards 00001..00006 rewrite all 90 GDN linear projections
    (*.linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight, ~2.023 GB BF16)
    into per-output-channel symmetric INT8 (ModelSlim W8A8_DYNAMIC layout),
    saving ~1.003 GB (~0.50 GiB/card at TP=2) with >=31.8 dB min / ~34.9 dB avg SNR.
  - quant_model_weights.safetensors.index.json and quant_model_description.json are updated.

Usage:
  python3 scripts/build_w8a8_gdn_overlay.py \
      --src /data/models/Qwen4-35B-A3B-w4a8 \
      --dst /data/models/Qwen4-35B-A3B-w4a8-opt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GDN_TARGET_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
)


def is_gdn_target(name: str) -> bool:
    return any(name.endswith(s) for s in GDN_TARGET_SUFFIXES)


def quantize_w8a8_dynamic(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Per-output-channel symmetric INT8 matching ModelSlim W8A8_DYNAMIC exact layout."""
    w_f32 = w_bf16.to(torch.float32)
    max_abs = w_f32.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp_min(1e-7)
    q = torch.clamp(torch.round(w_f32 / scale), -127, 127).to(torch.int8)
    offset = torch.zeros_like(scale, dtype=torch.float32)
    rec = q.to(torch.float32) * scale
    mse = ((w_f32 - rec) ** 2).mean().item()
    sig = (w_f32 ** 2).mean().item()
    snr_db = 10.0 * torch.log10(torch.tensor(sig / max(mse, 1e-12))).item()
    return q.contiguous(), scale.to(torch.float32).contiguous(), offset.contiguous(), snr_db


def _link_or_copy(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build non-destructive W8A8_DYNAMIC GDN overlay for Qwen4-35B-A3B-w4a8")
    ap.add_argument("--src", required=True, type=Path, help="Source Qwen4-35B-A3B-w4a8 checkpoint directory")
    ap.add_argument("--dst", required=True, type=Path, help="Destination overlay directory")
    ap.add_argument("--force", action="store_true", help="Overwrite destination directory if it already exists")
    args = ap.parse_args()

    src_dir: Path = args.src.resolve()
    dst_dir: Path = args.dst.resolve()
    if src_dir == dst_dir:
        raise ValueError("--dst must be a distinct directory from --src")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source checkpoint directory not found: {src_dir}")

    t0 = time.perf_counter()
    if dst_dir.exists():
        if not args.force:
            raise FileExistsError(f"Destination {dst_dir} already exists (pass --force to overwrite)")
        print(f"Removing existing {dst_dir} ...")
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    index_path = src_dir / "quant_model_weights.safetensors.index.json"
    desc_path = src_dir / "quant_model_description.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    desc = json.loads(desc_path.read_text(encoding="utf-8"))

    weight_map: dict[str, str] = dict(index["weight_map"])
    target_shards = sorted({shard for name, shard in weight_map.items() if is_gdn_target(name)})
    print(f"Found {len(target_shards)} shards containing GDN projections: {target_shards}")

    skip_names = set(target_shards) | {index_path.name, desc_path.name}
    for entry in sorted(src_dir.iterdir()):
        if entry.name in skip_names:
            continue
        dst = dst_dir / entry.name
        if entry.is_dir():
            shutil.copytree(entry, dst, copy_function=_link_or_copy)
        else:
            _link_or_copy(entry, dst)
    print(f"Linked/copied untouched files into {dst_dir}")

    quantized_count = 0
    bf16_bytes_before = 0
    int8_bytes_after = 0
    snrs: list[float] = []
    new_weight_map = dict(weight_map)
    new_desc = dict(desc)

    for shard_name in target_shards:
        src_shard = src_dir / shard_name
        dst_shard = dst_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        shard_q = 0
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                t = f.get_tensor(k)
                if is_gdn_target(k):
                    assert t.dtype == torch.bfloat16 and t.ndim == 2, f"Unexpected {k}: {t.dtype} {t.shape}"
                    bf16_bytes_before += t.nbytes
                    q, sc, off, snr = quantize_w8a8_dynamic(t)
                    int8_bytes_after += q.nbytes + sc.nbytes + off.nbytes
                    snrs.append(snr)
                    base = k[: -len(".weight")]
                    k_sc = f"{base}.weight_scale"
                    k_off = f"{base}.weight_offset"
                    tensors[k] = q
                    tensors[k_sc] = sc
                    tensors[k_off] = off
                    new_weight_map[k] = shard_name
                    new_weight_map[k_sc] = shard_name
                    new_weight_map[k_off] = shard_name
                    new_desc[k] = "W8A8_DYNAMIC"
                    new_desc[k_sc] = "W8A8_DYNAMIC"
                    new_desc[k_off] = "W8A8_DYNAMIC"
                    quantized_count += 1
                    shard_q += 1
                else:
                    tensors[k] = t
        save_file(tensors, str(dst_shard), metadata=meta)
        print(f"  Rewrote {shard_name}: quantized {shard_q} GDN tensors ({dst_shard.stat().st_size / 1e9:.3f} GB)")

    new_index = dict(index)
    new_index["weight_map"] = new_weight_map
    if isinstance(new_index.get("metadata"), dict) and "total_size" in new_index["metadata"]:
        new_index["metadata"] = dict(new_index["metadata"])
        new_index["metadata"]["total_size"] = (
            int(new_index["metadata"]["total_size"]) - bf16_bytes_before + int8_bytes_after
        )
    (dst_dir / index_path.name).write_text(json.dumps(new_index, indent=2) + "\n", encoding="utf-8")
    (dst_dir / desc_path.name).write_text(json.dumps(new_desc, indent=2) + "\n", encoding="utf-8")

    saved_gb = (bf16_bytes_before - int8_bytes_after) / 1e9
    print(
        f"\nDONE in {time.perf_counter() - t0:.1f}s: quantized {quantized_count} GDN projections, "
        f"saved {saved_gb:.3f} GB ({bf16_bytes_before / 1e9:.3f} GB -> {int8_bytes_after / 1e9:.3f} GB), "
        f"min SNR={min(snrs):.2f} dB, avg SNR={sum(snrs) / len(snrs):.2f} dB."
    )


if __name__ == "__main__":
    main()
