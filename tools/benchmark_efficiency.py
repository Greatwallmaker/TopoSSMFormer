#!/usr/bin/env python3
"""Profile TopoSSMFormer latency, peak VRAM, and throughput on a single CUDA GPU."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topossmformer.datasets import build_crop_tensors, collate_mesh_crops, load_rich_npz_tile
from topossmformer.models import TopoSSMFormer
from topossmformer.utils import load_yaml_config, move_batch_to_device


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark TopoSSMFormer GPU latency & peak VRAM.")
    ap.add_argument("--config", type=str, default=str(ROOT / "configs/mingwall3d.yaml"))
    ap.add_argument("--tile", type=str, default=str(ROOT / "sample_data/Tile_S04_+010_mini.npz"))
    ap.add_argument("--crop-faces", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for spconv benchmarking.")

    device = torch.device("cuda:0")
    cfg = load_yaml_config(args.config)
    ds_cfg, m_cfg = cfg["dataset"], cfg["model"]

    model = TopoSSMFormer(
        num_classes=int(ds_cfg["num_classes"]),
        voxel_size=float(m_cfg["voxel_size"]),
        geom_dim=int(m_cfg.get("geom_dim", 12)),
        edge_dim=int(m_cfg.get("edge_dim", 7)),
        face_dim=int(m_cfg.get("face_dim", 64)),
        cs=tuple(m_cfg.get("cs", [48, 96, 160, 224, 288])),
        patch_size=int(m_cfg.get("patch_size", 256)),
        state_dim=int(m_cfg.get("state_dim", 16)),
        chunk_size=int(m_cfg.get("chunk_size", 64)),
        drop_path=float(m_cfg.get("drop_path", 0.15)),
    ).to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    tile = load_rich_npz_tile(args.tile, num_classes=int(ds_cfg["num_classes"]))
    n_avail = len(tile["centroids"])
    n_crop = min(args.crop_faces or int(ds_cfg["crop_faces"]), n_avail)
    node_ids = np.sort(tile["morton"][:n_crop])
    crop = build_crop_tensors(tile, node_ids, augment=False)
    batch = move_batch_to_device(collate_mesh_crops([crop]), device)

    for _ in range(args.warmup):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(batch)
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(batch)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times))
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    kfaces_s = (n_crop / (mean_ms / 1000.0)) / 1000.0
    print(f"GPU            : {torch.cuda.get_device_name(device)}")
    print(f"Model Params   : {n_params / 1e6:.2f} M")
    print(f"Crop Faces     : {n_crop:,}")
    print(f"Mean Latency   : {mean_ms:.2f} ms (BF16, batch=1, {args.runs} runs)")
    print(f"Throughput     : {kfaces_s:.1f}k faces/s")
    print(f"Peak VRAM      : {peak_gib:.2f} GiB")


if __name__ == "__main__":
    main()
