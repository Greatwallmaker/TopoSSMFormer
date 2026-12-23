"""Unified rich textured-mesh dataset loader for MingWall3D, SUM, and seMet.

Loads prepackaged ``.npz`` tiles containing face geometry, 15-point T_4 barycentric UV RGB
samples, and shared-edge dual-graph connectivity, supporting class-balanced spatial anchor
cropping during training and 100%-coverage overlapping Morton-ordered tiling at evaluation.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

_MINGWALL3D_META: Dict = {
    "num_classes": 7,
    "ignore_index": -1,
    "class_names": [
        "background",
        "watchtower",
        "rampart_walkway",
        "ascent_stairs",
        "brick_wall",
        "stone_wall",
        "parapet",
    ],
    "palette": [
        [180, 180, 180],
        [0, 102, 204],
        [230, 180, 34],
        [127, 127, 127],
        [46, 158, 91],
        [204, 68, 51],
        [186, 66, 172],
    ],
    "voxel_size": 0.25,
    "crop_faces": 49152,
    "crops_per_tile": 4,
}

DATASET_META: Dict[str, Dict] = {
    "mingwall3d": _MINGWALL3D_META,
    "gw7": _MINGWALL3D_META,
    "sum": {
        "num_classes": 6,
        "ignore_index": -1,
        "class_names": [
            "terrain",
            "high_vegetation",
            "building",
            "water",
            "vehicle",
            "boat",
        ],
        "palette": [
            [170, 85, 0],
            [0, 170, 0],
            [255, 255, 0],
            [0, 255, 255],
            [255, 0, 255],
            [0, 0, 153],
        ],
        "voxel_size": 0.50,
        "crop_faces": 65536,
        "crops_per_tile": 3,
    },
    "semet": {
        "num_classes": 4,
        "ignore_index": -1,
        "class_names": ["terrain", "high_vegetation", "building", "vehicle"],
        "palette": [
            [170, 85, 0],
            [0, 170, 0],
            [255, 255, 0],
            [255, 0, 255],
        ],
        "voxel_size": 0.40,
        "crop_faces": 65536,
        "crops_per_tile": 4,
    },
}


def compute_morton_order(xyz: np.ndarray) -> np.ndarray:
    """Fast 3D 10-bit Morton Z-order sort on ``(N, 3)`` coordinates."""
    pmin = xyz.min(axis=0)
    pmax = xyz.max(axis=0)
    span = np.maximum(pmax - pmin, 1e-6)
    q = np.clip(((xyz - pmin) / span * 1023.0).astype(np.uint32), 0, 1023)

    def _split3(v: np.ndarray) -> np.ndarray:
        v = (v | (v << np.uint32(16))) & np.uint32(0x030000FF)
        v = (v | (v << np.uint32(8))) & np.uint32(0x0300F00F)
        v = (v | (v << np.uint32(4))) & np.uint32(0x030C30C3)
        v = (v | (v << np.uint32(2))) & np.uint32(0x09249249)
        return v

    code = _split3(q[:, 0]) | (_split3(q[:, 1]) << np.uint32(1)) | (_split3(q[:, 2]) << np.uint32(2))
    return np.argsort(code, kind="mergesort").astype(np.int32)


def extract_induced_subgraph(
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    node_ids: np.ndarray,
    total_nodes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract induced directed dual-graph edges for a face subset ``node_ids``."""
    remap = np.full(total_nodes, -1, dtype=np.int32)
    remap[node_ids] = np.arange(len(node_ids), dtype=np.int32)
    src = remap[edge_index[0]]
    dst = remap[edge_index[1]]
    keep = (src >= 0) & (dst >= 0)
    return np.vstack([src[keep], dst[keep]]).astype(np.int64), edge_attr[keep].astype(np.float32)


def compute_class_weights(
    tiles: List[Dict], num_classes: int, power: float = 0.35
) -> np.ndarray:
    """Smooth area-based inverse-frequency class weights clipped to ``[0.5, 6.0]``."""
    area_hist = np.zeros(num_classes, dtype=np.float64)
    for t in tiles:
        lbl = t["labels"]
        ar = t["areas"]
        for c in range(num_classes):
            area_hist[c] += float(ar[lbl == c].sum())
    area_hist = np.maximum(area_hist, 1.0)
    freq = area_hist / area_hist.sum()
    w = (1.0 / freq) ** power
    w = w / np.mean(w)
    w = np.clip(w, 0.5, 6.0)
    return w.astype(np.float32)


def load_rich_npz_tile(npz_path: str | Path, num_classes: int = 7) -> Dict:
    """Load a single prepackaged rich textured-mesh ``.npz`` tile into memory."""
    p = Path(npz_path)
    with np.load(p) as d:
        centroids = d["centroids"].astype(np.float32)
        normals = d["normals"].astype(np.float32)
        areas = d["areas"].astype(np.float32)
        edge_lens = d["edge_lens"].astype(np.float32)
        verts_rel = d["verts_rel"].astype(np.float32)
        bary15_rgb = d["bary15_rgb"].astype(np.uint8)
        dual_edge_index = d["dual_edge_index"].astype(np.int32)
        dual_edge_attr = d["dual_edge_attr"].astype(np.float32)
        labels = (
            d["labels"].astype(np.int64)
            if "labels" in d.files
            else np.full(len(centroids), -1, dtype=np.int64)
        )
    z_p05 = float(np.percentile(centroids[:, 2], 5.0))
    z_span = max(float(np.percentile(centroids[:, 2], 95.0) - z_p05), 1.0)
    z_rel = ((centroids[:, 2] - z_p05) / z_span).astype(np.float32)
    morton = compute_morton_order(centroids)
    morton_inv = np.empty(len(morton), dtype=np.int32)
    morton_inv[morton] = np.arange(len(morton), dtype=np.int32)
    cls_indices = [np.nonzero(labels == c)[0].astype(np.int32) for c in range(num_classes)]
    present_cls = [c for c in range(num_classes) if len(cls_indices[c]) > 0]
    return {
        "name": p.stem,
        "centroids": centroids,
        "normals": normals,
        "areas": areas,
        "edge_lens": edge_lens,
        "verts_rel": verts_rel,
        "bary15_rgb": bary15_rgb,
        "dual_edge_index": dual_edge_index,
        "dual_edge_attr": dual_edge_attr,
        "labels": labels,
        "z_rel": z_rel,
        "morton": morton,
        "morton_inv": morton_inv,
        "cls_indices": cls_indices,
        "present_cls": present_cls,
    }


def build_crop_tensors(
    tile: Dict,
    node_ids: np.ndarray,
    augment: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Assemble model-ready face, UV-lattice, and dual-graph tensors for a spatial crop."""
    n_total = len(tile["centroids"])
    coords = tile["centroids"][node_ids].copy()
    normals = tile["normals"][node_ids].copy()
    areas = tile["areas"][node_ids].copy()
    edge_lens = tile["edge_lens"][node_ids].copy()
    verts_rel = tile["verts_rel"][node_ids].copy()
    bary15 = tile["bary15_rgb"][node_ids].astype(np.float32) / 255.0
    z_rel = tile["z_rel"][node_ids].copy()
    labels = tile["labels"][node_ids].copy()

    edge_index, edge_attr = extract_induced_subgraph(
        tile["dual_edge_index"], tile["dual_edge_attr"], node_ids, n_total
    )

    center = np.array(
        [np.mean(coords[:, 0]), np.mean(coords[:, 1]), np.min(coords[:, 2])], dtype=np.float32
    )
    coords -= center[None, :]

    if augment:
        if rng is None:
            rng = np.random.default_rng()
        # 1. Random Z-axis yaw rotation in [0, 2pi)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        ca, sa = math.cos(ang), math.sin(ang)
        R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        coords = coords @ R.T
        normals = normals @ R.T
        verts_rel = verts_rel @ R.T
        if len(edge_attr) > 0:
            edge_attr[:, :3] = edge_attr[:, :3] @ R.T

        # 2. Random horizontal flips
        if rng.random() < 0.5:
            coords[:, 0] *= -1.0
            normals[:, 0] *= -1.0
            verts_rel[:, :, 0] *= -1.0
            if len(edge_attr) > 0:
                edge_attr[:, 0] *= -1.0
        if rng.random() < 0.5:
            coords[:, 1] *= -1.0
            normals[:, 1] *= -1.0
            verts_rel[:, :, 1] *= -1.0
            if len(edge_attr) > 0:
                edge_attr[:, 1] *= -1.0

        # 3. Random isotropic scaling in [0.9, 1.1]
        sc = float(rng.uniform(0.90, 1.10))
        coords *= sc
        edge_lens *= sc
        verts_rel *= sc
        areas *= sc * sc
        if len(edge_attr) > 0:
            edge_attr[:, :4] *= sc

        # 4. Mild Gaussian coordinate jitter (sigma = 1 cm)
        coords += rng.normal(0.0, 0.01, size=coords.shape).astype(np.float32)

        # 5. Photometric UV augmentation consistent across all 15 sub-triangle samples
        if rng.random() < 0.8:
            gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
            bias = rng.uniform(-0.06, 0.06, size=(1, 1, 3)).astype(np.float32)
            bary15 = np.clip(bary15 * gain + bias, 0.0, 1.0)
        if rng.random() < 0.3:
            noise = rng.normal(0.0, 0.02, size=bary15.shape).astype(np.float32)
            bary15 = np.clip(bary15 + noise, 0.0, 1.0)

    rho = max(float(np.linalg.norm(coords.std(axis=0))), 1.0)
    rel_xyz = coords / rho
    geom = np.concatenate(
        [
            rel_xyz,
            normals,
            np.abs(normals[:, 2:3]),
            z_rel[:, None],
            np.log1p(np.maximum(areas, 0.0))[:, None],
            np.log1p(np.maximum(edge_lens, 0.0)),
        ],
        axis=-1,
    ).astype(np.float32)

    # Interior T_4 core-orbit RGB mean (indices [6, 7, 10])
    rgb_center = bary15[:, [6, 7, 10], :].mean(axis=1)

    return {
        "coords": torch.from_numpy(coords),
        "normals": torch.from_numpy(normals),
        "geom": torch.from_numpy(geom),
        "rgb": torch.from_numpy(rgb_center),
        "bary15": torch.from_numpy(bary15),
        "areas": torch.from_numpy(areas),
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr),
        "labels": torch.from_numpy(labels),
        "node_ids": torch.from_numpy(node_ids.astype(np.int64)),
    }


def collate_mesh_crops(batch_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Concatenate variable-size mesh crops into a unified sparse/dual-graph mini-batch."""
    coords, normals, geom, rgb, bary15, areas, labels, node_ids, b_vec = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    e_idx_list, e_attr_list = [], []
    offset = 0
    for b_i, item in enumerate(batch_list):
        n = item["coords"].shape[0]
        coords.append(item["coords"])
        normals.append(item["normals"])
        geom.append(item["geom"])
        rgb.append(item["rgb"])
        bary15.append(item["bary15"])
        areas.append(item["areas"])
        labels.append(item["labels"])
        node_ids.append(item["node_ids"])
        b_vec.append(torch.full((n,), b_i, dtype=torch.long))
        if item["edge_index"].numel() > 0:
            e_idx_list.append(item["edge_index"] + offset)
            e_attr_list.append(item["edge_attr"])
        offset += n

    if e_idx_list:
        edge_index = torch.cat(e_idx_list, dim=1)
        edge_attr = torch.cat(e_attr_list, dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 7), dtype=torch.float32)

    return {
        "coords": torch.cat(coords, dim=0),
        "normals": torch.cat(normals, dim=0),
        "geom": torch.cat(geom, dim=0),
        "rgb": torch.cat(rgb, dim=0),
        "bary15": torch.cat(bary15, dim=0),
        "areas": torch.cat(areas, dim=0),
        "labels": torch.cat(labels, dim=0),
        "node_ids": torch.cat(node_ids, dim=0),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "batch": torch.cat(b_vec, dim=0),
        "batch_size": len(batch_list),
    }


class UnifiedRichMeshDataset(Dataset):
    """RAM-cached textured-mesh dataset for MingWall3D, SUM, and seMet."""

    def __init__(
        self,
        cache_dir: str | Path,
        dataset_name: str,
        split: str,
        crop_faces: Optional[int] = None,
        crops_per_tile: Optional[int] = None,
        augment: bool = False,
        seed: int = 42,
        max_tiles: Optional[int] = None,
        tile_names: Optional[List[str]] = None,
    ):
        super().__init__()
        if dataset_name not in DATASET_META:
            raise ValueError(f"Unknown dataset {dataset_name!r}; expected one of {list(DATASET_META)}")
        self.meta = DATASET_META[dataset_name]
        self.dataset_name = dataset_name
        self.num_classes = self.meta["num_classes"]
        self.ignore_index = self.meta["ignore_index"]
        self.split = split
        self.augment = augment
        self.crop_faces = crop_faces or self.meta["crop_faces"]
        self.crops_per_tile = crops_per_tile or self.meta["crops_per_tile"]
        self.rng = np.random.default_rng(seed)

        sp_dir = Path(cache_dir) / split
        npz_files = sorted(sp_dir.glob("*.npz"))
        if tile_names is not None:
            wanted = {Path(n).stem for n in tile_names}
            npz_files = [p for p in npz_files if p.stem in wanted]
            found = {p.stem for p in npz_files}
            missing = sorted(wanted - found)
            if missing:
                raise FileNotFoundError(f"Requested tiles not found in {sp_dir}: {missing}")
        if max_tiles is not None:
            npz_files = npz_files[:max_tiles]
        if not npz_files:
            raise FileNotFoundError(f"No .npz tiles found in {sp_dir}")

        with ThreadPoolExecutor(max_workers=min(8, len(npz_files))) as ex:
            self.tiles: List[Dict] = list(
                ex.map(lambda p: load_rich_npz_tile(p, self.num_classes), npz_files)
            )

        self.class_weights = (
            compute_class_weights(self.tiles, self.num_classes) if split == "train" else None
        )

    def __len__(self) -> int:
        if self.split == "train":
            return len(self.tiles) * self.crops_per_tile
        return len(self.tiles)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tile = self.tiles[idx % len(self.tiles)]
        n = len(tile["centroids"])
        if n <= self.crop_faces:
            node_ids = np.arange(n, dtype=np.int32)
        else:
            if self.rng.random() < 0.70 and len(tile["present_cls"]) > 0:
                c = int(self.rng.choice(tile["present_cls"]))
                c_ids = tile["cls_indices"][c]
                anchor_face = int(c_ids[self.rng.integers(0, len(c_ids))])
                if self.rng.random() < 0.5:
                    d2 = np.sum((tile["centroids"] - tile["centroids"][anchor_face]) ** 2, axis=-1)
                    node_ids = np.argpartition(d2, self.crop_faces)[: self.crop_faces].astype(np.int32)
                else:
                    m = tile["morton"]
                    pos = int(tile["morton_inv"][anchor_face])
                    st = max(0, min(pos - self.crop_faces // 2, n - self.crop_faces))
                    node_ids = m[st : st + self.crop_faces]
            else:
                st = int(self.rng.integers(0, n - self.crop_faces + 1))
                node_ids = tile["morton"][st : st + self.crop_faces]
            node_ids = np.sort(node_ids)
        return build_crop_tensors(tile, node_ids, augment=self.augment, rng=self.rng)

    def iter_eval_crops(
        self, tile_idx: int, overlap_ratio: float = 0.25
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield overlapping Morton-ordered crops covering 100% of faces in a tile."""
        tile = self.tiles[tile_idx]
        n = len(tile["centroids"])
        m = tile["morton"]
        if n <= self.crop_faces:
            yield build_crop_tensors(tile, np.arange(n, dtype=np.int32), augment=False)
            return
        step = max(int(self.crop_faces * (1.0 - overlap_ratio)), 1)
        starts = list(range(0, max(1, n - self.crop_faces + 1), step))
        if starts[-1] + self.crop_faces < n:
            starts.append(n - self.crop_faces)
        for st in starts:
            node_ids = np.sort(m[st : st + self.crop_faces])
            yield build_crop_tensors(tile, node_ids, augment=False)
