#!/usr/bin/env python3
"""Standalone inference on a single prepackaged .npz tile or raw textured .ply mesh.

Outputs face-level predicted class IDs (.npy), optional semantic-colored .ply mesh,
and a per-class 3D surface-area inventory summary (.json).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prepare_mesh_cache import convert_ply_to_npz
from topossmformer.datasets import DATASET_META, load_rich_npz_tile
from topossmformer.models import TopoSSMFormer
from topossmformer.utils import load_yaml_config, predict_tile_full


def export_colored_ply(
    src_ply: Path, pred_labels: np.ndarray, palette: list[list[int]], out_ply: Path
) -> None:
    """Write a copy of ``src_ply`` with per-face semantic ``label`` and RGB colors."""
    from plyfile import PlyData, PlyElement

    ply = PlyData.read(str(src_ply))
    v_el = ply["vertex"]
    f_el = ply["face"]
    n_faces = len(f_el)
    if len(pred_labels) != n_faces:
        raise ValueError(f"Face count mismatch: {len(pred_labels)} vs {n_faces}")

    pal = np.asarray(palette, dtype=np.uint8)
    colors = pal[np.clip(pred_labels, 0, len(pal) - 1)]

    face_dtype = [
        ("vertex_indices", "O"),
        ("label", "i4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    face_arr = np.empty(n_faces, dtype=face_dtype)
    face_arr["vertex_indices"] = f_el["vertex_indices"]
    face_arr["label"] = pred_labels.astype(np.int32)
    face_arr["red"] = colors[:, 0]
    face_arr["green"] = colors[:, 1]
    face_arr["blue"] = colors[:, 2]

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([v_el, PlyElement.describe(face_arr, "face")], text=False).write(str(out_ply))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TopoSSMFormer inference on a single .npz or .ply tile.")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--input", type=str, required=True, help="Input .npz tile or textured .ply mesh.")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--overlap", type=float, default=None, help="Crop overlap ratio (default from config).")
    ap.add_argument("--tta-rots", type=int, default=None, help="Z-axis rotation TTA passes (default from config, 1).")
    ap.add_argument("--source-ply", type=str, default=None, help="Optional .ply geometry for colored PLY export.")
    ap.add_argument(
        "--allow-face-rgb-fallback",
        action="store_true",
        help="Allow falling back to PLY face RGB if UV textures are missing (disabled by default).",
    )
    args = ap.parse_args()

    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    ev_cfg = cfg.get("eval", {})
    meta = DATASET_META[ds_cfg["name"]]
    overlap = float(args.overlap if args.overlap is not None else ev_cfg.get("overlap_ratio", 0.25))
    tta_rots = int(args.tta_rots if args.tta_rots is not None else ev_cfg.get("tta_rots", 1))
    label_offset = 1 if ds_cfg["name"] in ("sum", "semet") else 0

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    voxel_size = float(m_cfg["voxel_size"])
    ck_vox = ck.get("config", {}).get("model", {}).get("voxel_size") if isinstance(ck, dict) else None
    if ck_vox is not None and abs(float(ck_vox) - voxel_size) > 1e-6:
        print(f"[INFO] Adopting checkpoint model.voxel_size={float(ck_vox):.4g} (overriding YAML {voxel_size:.4g}).")
        voxel_size = float(ck_vox)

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

    src_ply = Path(args.source_ply) if args.source_ply else (in_path if in_path.suffix.lower() == ".ply" else None)

    if in_path.suffix.lower() == ".ply":
        with tempfile.TemporaryDirectory() as td:
            tmp_npz = Path(td) / f"{in_path.stem}.npz"
            convert_ply_to_npz(
                in_path,
                tmp_npz,
                label_offset=label_offset,
                num_classes=meta["num_classes"],
                allow_face_rgb_fallback=args.allow_face_rgb_fallback,
            )
            tile = load_rich_npz_tile(tmp_npz, num_classes=meta["num_classes"])
    else:
        tile = load_rich_npz_tile(in_path, num_classes=meta["num_classes"])

    preds, _ = predict_tile_full(
        model=model,
        tile=tile,
        num_classes=meta["num_classes"],
        crop_faces=int(ds_cfg["crop_faces"]),
        device=device,
        use_amp=(device.type == "cuda"),
        overlap_ratio=overlap,
        tta_rots=tta_rots,
    )

    npy_path = out_dir / f"{in_path.stem}_pred.npy"
    np.save(npy_path, preds.astype(np.int8))

    # Direct face-level 3D surface-area inventory summary
    area_summary = {}
    for c, cname in enumerate(meta["class_names"]):
        m = preds == c
        area_summary[cname] = {
            "faces": int(m.sum()),
            "surface_area_m2": round(float(tile["areas"][m].sum()), 2),
        }
    json_path = out_dir / f"{in_path.stem}_surface_area.json"
    json_path.write_text(json.dumps(area_summary, indent=2), encoding="utf-8")
    print(f"[INFER] Saved face predictions -> {npy_path}")
    print(f"[INFER] Saved 3D surface-area inventory -> {json_path}")

    if src_ply is not None and src_ply.is_file():
        ply_out = out_dir / f"{in_path.stem}_semantic.ply"
        export_colored_ply(src_ply, preds, meta["palette"], ply_out)
        print(f"[INFER] Exported semantic-colored mesh -> {ply_out}")


if __name__ == "__main__":
    main()
