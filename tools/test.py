#!/usr/bin/env python3
"""Evaluate a trained TopoSSMFormer checkpoint on MingWall3D, SUM, or seMet.

Reports area-weighted & face-weighted mIoU/OA/mAcc/mF1, per-class IoU, shared-edge bF1,
optional Z-rotation TTA, and 3D geospatial continuity & surface-area diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topossmformer.datasets import DATASET_META, UnifiedRichMeshDataset
from topossmformer.models import TopoSSMFormer
from topossmformer.utils import (
    compute_geospatial_metrics,
    evaluate_predictions,
    load_yaml_config,
    predict_tile_full,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate a pretrained TopoSSMFormer checkpoint.")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    ap.add_argument("--data-dir", type=str, default=None, help="Override dataset.cache_dir.")
    ap.add_argument("--split", type=str, default="test", choices=["validate", "test"])
    ap.add_argument("--overlap", type=float, default=None, help="Crop overlap ratio (default from config).")
    ap.add_argument("--tta-rots", type=int, default=None, help="Z-axis rotation TTA passes (default from config, 1).")
    ap.add_argument("--voxel-size", type=float, default=None, help="Override model.voxel_size.")
    ap.add_argument(
        "--geospatial",
        "--hbim",
        dest="geospatial",
        action="store_true",
        help="Compute 3D continuity & surface-area diagnostics (1/2/3-ring bF1, Frag_fg, area bias & MAPE).",
    )
    ap.add_argument("--save-json", type=str, default=None, help="Optional output JSON report path.")
    ap.add_argument("--save-preds-dir", type=str, default=None, help="Optional dir for per-tile .npy preds.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    ev_cfg = cfg.get("eval", {})

    dataset_name = ds_cfg["name"]
    meta = DATASET_META[dataset_name]
    cache_dir = args.data_dir or ds_cfg["cache_dir"]
    crop_faces = int(ds_cfg["crop_faces"])
    overlap = float(args.overlap if args.overlap is not None else ev_cfg.get("overlap_ratio", 0.25))
    tta_rots = int(args.tta_rots if args.tta_rots is not None else ev_cfg.get("tta_rots", 1))
    voxel_size = float(args.voxel_size if args.voxel_size is not None else m_cfg["voxel_size"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = UnifiedRichMeshDataset(
        cache_dir, dataset_name, args.split, crop_faces=crop_faces, crops_per_tile=1, augment=False
    )

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ck_vox = ck.get("config", {}).get("model", {}).get("voxel_size") if isinstance(ck, dict) else None
    if args.voxel_size is None and ck_vox is not None and abs(float(ck_vox) - voxel_size) > 1e-6:
        print(f"[INFO] Adopting checkpoint model.voxel_size={float(ck_vox):.4g} (overriding YAML {voxel_size:.4g}).")
        voxel_size = float(ck_vox)
    elif args.voxel_size is not None and ck_vox is not None and abs(float(ck_vox) - voxel_size) > 1e-6:
        print(f"[WARN] --voxel-size={voxel_size:.4g} differs from checkpoint voxel_size={float(ck_vox):.4g}.")

    model = TopoSSMFormer(
        num_classes=meta["num_classes"],
        voxel_size=voxel_size,
        geom_dim=int(m_cfg.get("geom_dim", 12)),
        edge_dim=int(m_cfg.get("edge_dim", 7)),
        face_dim=int(m_cfg.get("face_dim", 64)),
        cs=tuple(m_cfg.get("cs", [48, 96, 160, 224, 288])),
        patch_size=int(m_cfg.get("patch_size", 256)),
        state_dim=int(m_cfg.get("state_dim", 16)),
        chunk_size=int(m_cfg.get("chunk_size", 64)),
        drop_path=float(m_cfg.get("drop_path", 0.15)),
    )
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    preds_by_name: Dict[str, np.ndarray] = {}
    for tile in ds.tiles:
        preds, _ = predict_tile_full(
            model=model,
            tile=tile,
            num_classes=ds.num_classes,
            crop_faces=crop_faces,
            device=device,
            use_amp=(device.type == "cuda"),
            overlap_ratio=overlap,
            tta_rots=tta_rots,
        )
        preds_by_name[tile["name"]] = preds

    metrics = evaluate_predictions(
        tiles=ds.tiles,
        preds_by_name=preds_by_name,
        num_classes=ds.num_classes,
        class_names=meta["class_names"],
        ignore_index=ds.ignore_index,
    )
    print(
        f"[{dataset_name.upper()} {args.split} | {tta_rots}x TTA | overlap={overlap:.2f}]\n"
        f"  Area-weighted : mIoU={metrics['area_weighted']['mIoU']:.2f}% | "
        f"OA={metrics['area_weighted']['OA']:.2f}% | mF1={metrics['area_weighted']['mF1']:.2f}%\n"
        f"  Face-weighted : mIoU={metrics['face_weighted']['mIoU']:.2f}% | "
        f"OA={metrics['face_weighted']['OA']:.2f}%\n"
        f"  Shared-edge   : bF1={metrics['boundary']['bF1']:.2f}% "
        f"(P={metrics['boundary']['bPrec']:.2f}%, R={metrics['boundary']['bRec']:.2f}%)\n"
        f"  Per-class IoU : {metrics['area_weighted']['per_class_iou']}"
    )

    report = {"dataset": dataset_name, "split": args.split, "tta_rots": tta_rots, "metrics": metrics}
    if args.geospatial:
        geo_diag = compute_geospatial_metrics(
            tiles=ds.tiles,
            preds_by_name=preds_by_name,
            num_classes=ds.num_classes,
            class_names=meta["class_names"],
            foreground_start=int(ev_cfg.get("foreground_start", 1)),
        )
        report["geospatial"] = geo_diag
        rb = geo_diag["ring_bf1"]
        print(
            f"  Ring Boundary : 1/2/3-ring bF1={rb['ring1_bF1']:.2f}% / {rb['ring2_bF1']:.2f}% / {rb['ring3_bF1']:.2f}%\n"
            f"  3D Continuity : Frag_fg={geo_diag['frag_fg']:.2f}x | "
            f"FG Total Bias={geo_diag['fg_total_rel_err_pct']}% | FG Area MAPE={geo_diag['fg_area_mape_pct']}%"
        )

    if args.save_preds_dir:
        out_p = Path(args.save_preds_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        for name, arr in preds_by_name.items():
            np.save(out_p / f"{name}.npy", arr.astype(np.int8))

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
