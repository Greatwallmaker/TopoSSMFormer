#!/usr/bin/env python3
"""Convert photogrammetric textured PLY meshes + UV texture atlases into TopoSSMFormer
rich .npz caches (15-point order-4 T_4 barycentric RGB + geometry + shared-edge dual graph).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from plyfile import PlyData


def _build_t4_barycentric_weights() -> np.ndarray:
    """15-point order-4 triangular barycentric coordinates shrunk slightly inward (margin 0.02)."""
    pts = []
    for i in range(5):
        for j in range(5 - i):
            k = 4 - i - j
            pts.append((i / 4.0 * 0.94 + 0.02, j / 4.0 * 0.94 + 0.02, k / 4.0 * 0.94 + 0.02))
    return np.asarray(pts, dtype=np.float32)


BARY15 = _build_t4_barycentric_weights()


def build_dual_graph(
    fv: np.ndarray, centroids: np.ndarray, normals: np.ndarray, areas: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Build directed shared-edge mesh dual graph and 7-D edge attributes."""
    n_faces = len(fv)
    e0 = np.sort(fv[:, [0, 1]], axis=1)
    e1 = np.sort(fv[:, [1, 2]], axis=1)
    e2 = np.sort(fv[:, [2, 0]], axis=1)
    all_e = np.vstack([e0, e1, e2])
    f_ids = np.tile(np.arange(n_faces, dtype=np.int32), 3)

    keys = (all_e[:, 0].astype(np.uint64) << np.uint64(32)) | all_e[:, 1].astype(np.uint64)
    order = np.argsort(keys, kind="mergesort")
    keys_s, f_s = keys[order], f_ids[order]

    change = np.empty(len(keys_s) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(change)[0]
    counts = np.diff(starts)

    # Manifold shared edges (degree == 2)
    m2 = counts == 2
    s2 = starts[:-1][m2]
    f_a, f_b = f_s[s2], f_s[s2 + 1]
    src_list, dst_list = [f_a, f_b], [f_b, f_a]

    # Non-manifold seams (degree >= 3, capped at 6 faces per seam edge)
    m3 = counts >= 3
    if np.any(m3):
        es, ed = [], []
        for st, ct in zip(starts[:-1][m3], counts[m3]):
            grp = f_s[st : st + min(int(ct), 6)]
            for i in range(len(grp)):
                for j in range(len(grp)):
                    if i != j:
                        es.append(grp[i])
                        ed.append(grp[j])
        if es:
            src_list.append(np.asarray(es, dtype=np.int32))
            dst_list.append(np.asarray(ed, dtype=np.int32))

    src = np.concatenate(src_list)
    dst = np.concatenate(dst_list)
    ord_s = np.argsort(src, kind="mergesort")
    src, dst = src[ord_s], dst[ord_s]

    delta = centroids[dst] - centroids[src]
    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
    ndot = np.sum(normals[src] * normals[dst], axis=-1, keepdims=True)
    ncross = np.linalg.norm(np.cross(normals[src], normals[dst]), axis=-1, keepdims=True)
    log_ar = np.log((areas[dst, None] + 1e-6) / (areas[src, None] + 1e-6))
    edge_attr = np.concatenate([delta, dist, ndot, ncross, log_ar], axis=-1).astype(np.float32)
    return np.vstack([src, dst]).astype(np.int32), edge_attr


def convert_ply_to_npz(
    ply_path: Path,
    out_npz: Path,
    label_offset: int = 0,
    num_classes: int = 7,
    allow_face_rgb_fallback: bool = False,
) -> int:
    """Extract geometry, 15-pt T_4 UV RGB, and shared-edge dual graph from a textured PLY."""
    ply = PlyData.read(str(ply_path))
    tex_files = [
        c.split(None, 1)[1].strip()
        for c in ply.comments
        if c.startswith("TextureFile ")
    ]

    v_el = ply["vertex"]
    V = np.stack([v_el["x"], v_el["y"], v_el["z"]], axis=-1).astype(np.float32)
    f_el = ply["face"]
    n_faces = len(f_el)
    FV = np.vstack(f_el["vertex_indices"]).astype(np.int32)

    if "label" in f_el.data.dtype.names:
        raw_lbl = np.asarray(f_el["label"], dtype=np.int32) - label_offset
        labels = np.where((raw_lbl >= 0) & (raw_lbl < num_classes), raw_lbl, -1).astype(np.int8)
    else:
        labels = np.full(n_faces, -1, dtype=np.int8)

    p0, p1, p2 = V[FV[:, 0]], V[FV[:, 1]], V[FV[:, 2]]
    centroids = ((p0 + p1 + p2) / 3.0).astype(np.float32)
    cross_v = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(cross_v, axis=-1)
    areas = (0.5 * dbl_area).astype(np.float32)
    normals = (cross_v / np.maximum(dbl_area[:, None], 1e-8)).astype(np.float32)
    edge_lens = np.stack(
        [
            np.linalg.norm(p1 - p0, axis=-1),
            np.linalg.norm(p2 - p1, axis=-1),
            np.linalg.norm(p0 - p2, axis=-1),
        ],
        axis=-1,
    ).astype(np.float32)
    verts_rel = np.stack([p0 - centroids, p1 - centroids, p2 - centroids], axis=1).astype(np.float32)

    # Sample 15-pt barycentric RGB from UV texture atlases.
    # Never silently fall back to PLY face RGB (which stores semantic visualization colors
    # in labeled benchmarks such as MingWall3D). Require explicit --allow-face-rgb-fallback
    # for untextured meshes, while gracefully neutral-filling isolated hole-fill faces with
    # invalid texnumber when all referenced texture atlases exist.
    bary15_rgb = np.zeros((n_faces, 15, 3), dtype=np.uint8)
    has_uv = "texcoord" in f_el.data.dtype.names and len(tex_files) > 0
    sampled = np.zeros(n_faces, dtype=bool)
    missing_textures = []
    if not has_uv:
        if not allow_face_rgb_fallback:
            raise FileNotFoundError(
                f"PLY {ply_path.name} lacks UV texcoord attributes or TextureFile header declarations. "
                f"Provide UV-textured photogrammetric inputs, or pass --allow-face-rgb-fallback "
                f"explicitly for verified untextured meshes without semantic palette colors."
            )
    else:
        try:
            uv6 = np.vstack(f_el["texcoord"]).astype(np.float32).reshape(n_faces, 3, 2)
        except ValueError:
            raw_tc = f_el["texcoord"]
            uv6 = np.zeros((n_faces, 3, 2), dtype=np.float32)
            for fi, tc in enumerate(raw_tc):
                if len(tc) == 6:
                    uv6[fi] = np.asarray(tc, dtype=np.float32).reshape(3, 2)
        texnum = (
            np.asarray(f_el["texnumber"], dtype=np.int32)
            if "texnumber" in f_el.data.dtype.names
            else np.zeros(n_faces, dtype=np.int32)
        )
        for tid, tname in enumerate(tex_files):
            f_ids = np.nonzero(texnum == tid)[0]
            if len(f_ids) == 0:
                continue
            tp = ply_path.parent / tname
            if not tp.exists():
                missing_textures.append((tname, int(len(f_ids))))
                continue
            img = np.asarray(Image.open(tp).convert("RGB"))
            H, W = img.shape[:2]
            uv15 = np.einsum("sb,kbd->ksd", BARY15, uv6[f_ids])
            u15 = np.clip(np.round(uv15[..., 0] * (W - 1)).astype(np.int32), 0, W - 1)
            v15 = np.clip(np.round((1.0 - uv15[..., 1]) * (H - 1)).astype(np.int32), 0, H - 1)
            bary15_rgb[f_ids] = img[v15, u15]
            sampled[f_ids] = True

        if (missing_textures or not sampled.any()) and not allow_face_rgb_fallback:
            n_unsampled = int((~sampled).sum())
            miss_str = ", ".join(f"{name} ({cnt:,} faces)" for name, cnt in missing_textures) or "no valid UV faces"
            raise FileNotFoundError(
                f"Missing or unreadable UV texture atlases for {ply_path.name}: {miss_str} "
                f"({n_unsampled:,} / {n_faces:,} faces unsampled). Place paired texture images "
                f"next to the PLY file, or pass --allow-face-rgb-fallback explicitly for untextured meshes."
            )
        if not sampled.all() and not allow_face_rgb_fallback:
            n_unsampled = int((~sampled).sum())
            print(
                f"[WARN] {ply_path.name}: {n_unsampled:,} / {n_faces:,} isolated faces have invalid/unassigned "
                f"texnumber; filling with neutral gray (128) without reading PLY face RGB."
            )
            bary15_rgb[~sampled] = 128

    if (not sampled.all()) and allow_face_rgb_fallback:
        if all(ch in f_el.data.dtype.names for ch in ("red", "green", "blue")):
            face_rgb = np.stack([f_el["red"], f_el["green"], f_el["blue"]], axis=-1).astype(np.uint8)
            bary15_rgb[~sampled] = face_rgb[~sampled, None, :]

    edge_index, edge_attr = build_dual_graph(FV, centroids, normals, areas)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        centroids=centroids,
        normals=normals,
        areas=areas,
        edge_lens=edge_lens,
        verts_rel=verts_rel,
        bary15_rgb=bary15_rgb,
        dual_edge_index=edge_index,
        dual_edge_attr=edge_attr,
        labels=labels,
        bbox_min=V.min(axis=0).astype(np.float32),
        bbox_max=V.max(axis=0).astype(np.float32),
    )
    return n_faces


def _worker(job: Tuple[Path, Path, int, int, bool]) -> Tuple[str, int, float]:
    ply_path, out_npz, label_offset, num_classes, allow_face_rgb_fallback = job
    t0 = time.time()
    nf = convert_ply_to_npz(
        ply_path,
        out_npz,
        label_offset=label_offset,
        num_classes=num_classes,
        allow_face_rgb_fallback=allow_face_rgb_fallback,
    )
    return ply_path.name, nf, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description="Build rich .npz caches from textured PLY splits.")
    ap.add_argument("--mesh-dir", type=str, required=True, help="Root dir containing train/validate/test PLYs.")
    ap.add_argument("--out-dir", type=str, required=True, help="Output cache_rich root directory.")
    ap.add_argument("--preset", type=str, default="mingwall3d", choices=["mingwall3d", "gw7", "sum", "semet"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--allow-face-rgb-fallback",
        action="store_true",
        help="Allow falling back to PLY face RGB when UV textures are missing (disabled by default to prevent label-color leakage).",
    )
    args = ap.parse_args()

    preset_cfg = {
        "mingwall3d": (0, 7),
        "gw7": (0, 7),
        "sum": (1, 6),    # SUM raw labels 1..6 -> 0..5, 0 -> -1
        "semet": (1, 4),  # seMet raw labels 1..4 -> 0..3, -1/0 -> -1
    }
    label_offset, num_classes = preset_cfg[args.preset]
    mesh_root = Path(args.mesh_dir)
    out_root = Path(args.out_dir)

    jobs = []
    for sp in ("train", "validate", "test"):
        sp_dir = mesh_root / sp
        if not sp_dir.exists():
            continue
        for ply in sorted(sp_dir.glob("*.ply")):
            stem = ply.stem.replace("_groundtruth_L1", "")
            jobs.append((ply, out_root / sp / f"{stem}.npz", label_offset, num_classes, args.allow_face_rgb_fallback))

    if not jobs:
        raise FileNotFoundError(f"No .ply tiles found under {mesh_root}/{{train,validate,test}}")

    print(f"[CACHE] Converting {len(jobs)} PLY meshes (preset={args.preset}) -> {out_root}")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for name, nf, dt in ex.map(_worker, jobs):
            print(f"  {name}: {nf:,} faces ({dt:.1f}s)")
    print(f"[DONE] Built {len(jobs)} rich caches in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
