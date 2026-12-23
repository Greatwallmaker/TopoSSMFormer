#!/usr/bin/env python3
"""Zero-download installation verification on bundled Great Wall sample_data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topossmformer.datasets import build_crop_tensors, collate_mesh_crops, load_rich_npz_tile
from topossmformer.models import TopoSSMFormer
from topossmformer.utils import move_batch_to_device


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Verify TopoSSMFormer installation on bundled sample_data.")
    ap.add_argument("--checkpoint", type=str, default=None, help="Optional pretrained MingWall3D .pt checkpoint.")
    args = ap.parse_args()

    sample_npz = ROOT / "sample_data" / "Tile_S04_+010_mini.npz"
    if not sample_npz.is_file():
        raise FileNotFoundError(f"Missing bundled sample file: {sample_npz}")

    print(f"[1/4] Loading bundled Great Wall sample crop: {sample_npz.name}")
    tile = load_rich_npz_tile(sample_npz, num_classes=7)
    n_faces = len(tile["centroids"])
    n_edges = tile["dual_edge_index"].shape[1]
    print(f"      Faces: {n_faces:,} | Directed dual edges: {n_edges:,} | Bary15 shape: {tile['bary15_rgb'].shape}")

    print("[2/4] Instantiating TopoSSMFormer (num_classes=7, voxel_size=0.25)")
    model = TopoSSMFormer(num_classes=7, voxel_size=0.25)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Parameter count: {n_params:,} ({n_params / 1e6:.2f}M)")

    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd, strict=True)
        print(f"      Loaded checkpoint with strict=True: {args.checkpoint}")

    if not torch.cuda.is_available():
        print("[WARN] CUDA GPU not detected. spconv SparseConv3d requires CUDA for forward execution.")
        print("[PASS] CPU import, dataset parsing, and model instantiation verified.")
        return

    device = torch.device("cuda:0")
    model = model.to(device).eval()
    crop = build_crop_tensors(tile, np.arange(n_faces, dtype=np.int32), augment=False)
    batch = move_batch_to_device(collate_mesh_crops([crop]), device)

    print(f"[3/4] Running BF16 forward pass on {torch.cuda.get_device_name(device)}")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch)

    logits = out["logits"]
    aux_logits = out["aux_logits"]
    edge_logits = out["edge_logits"]
    assert logits.shape == (n_faces, 7), f"Unexpected logits shape: {logits.shape}"
    assert aux_logits.shape == (n_faces, 7), f"Unexpected aux_logits shape: {aux_logits.shape}"
    assert edge_logits.shape == (n_edges,), f"Unexpected edge_logits shape: {edge_logits.shape}"
    assert torch.isfinite(logits).all(), "Non-finite logits detected!"

    print(
        f"[4/4] Output verified: logits={tuple(logits.shape)}, aux={tuple(aux_logits.shape)}, "
        f"edge_logits={tuple(edge_logits.shape)}"
    )
    print("[PASS] TopoSSMFormer installation and forward pass verified cleanly.")


if __name__ == "__main__":
    main()
