"""Evaluation suite: area/face-weighted mIoU, OA, mAcc, mF1, shared-edge bF1,
full-tile overlapping inference with optional Z-rotation TTA, and 3D geospatial continuity & surface-area diagnostics.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..datasets.mesh_dataset import build_crop_tensors, collate_mesh_crops
from .config import move_batch_to_device


def compute_metrics_from_cm(cm: np.ndarray, class_names: List[str]) -> Dict:
    """Compute mIoU, OA, mAcc, mF1, and per-class IoU (%) from a confusion matrix."""
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom_iou = tp + fp + fn
    iou = np.where(denom_iou > 0, tp / np.maximum(denom_iou, 1e-12), np.nan)
    acc_c = np.where(cm.sum(axis=1) > 0, tp / np.maximum(cm.sum(axis=1), 1e-12), np.nan)
    denom_f1 = 2.0 * tp + fp + fn
    f1_c = np.where(denom_f1 > 0, 2.0 * tp / np.maximum(denom_f1, 1e-12), np.nan)
    oa = float(tp.sum() / max(cm.sum(), 1e-12))
    return {
        "mIoU": float(np.nanmean(iou) * 100.0),
        "OA": float(oa * 100.0),
        "mAcc": float(np.nanmean(acc_c) * 100.0),
        "mF1": float(np.nanmean(f1_c) * 100.0),
        "per_class_iou": {
            n: round(float(v * 100.0), 2) if not np.isnan(v) else None
            for n, v in zip(class_names, iou)
        },
    }


def evaluate_predictions(
    tiles: List[Dict],
    preds_by_name: Dict[str, np.ndarray],
    num_classes: int,
    class_names: List[str],
    ignore_index: int = -1,
) -> Dict:
    """Compute area-weighted, face-weighted, and shared-edge boundary F1 (edge-bF1) metrics."""
    cm_area = np.zeros((num_classes, num_classes), dtype=np.float64)
    cm_face = np.zeros((num_classes, num_classes), dtype=np.float64)
    b_tp = b_fp = b_fn = 0

    for t in tiles:
        name = t["name"]
        y = t["labels"]
        p = preds_by_name[name]
        ar = t["areas"]
        if len(p) != len(y):
            raise ValueError(f"Prediction length mismatch on {name}: {len(p)} vs {len(y)}")

        valid = (y >= 0) & (y < num_classes) & (y != ignore_index)
        yv, pv, av = y[valid], p[valid], ar[valid]
        flat = yv * num_classes + pv
        cm_face += np.bincount(flat, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )
        cm_area += np.bincount(flat, weights=av, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )

        # Shared-edge Boundary F1 over unique undirected mesh edges (src < dst)
        ei = t["dual_edge_index"]
        s, d = ei[0], ei[1]
        u_mask = (
            (s < d)
            & (y[s] >= 0)
            & (y[d] >= 0)
            & (y[s] < num_classes)
            & (y[d] < num_classes)
            & (y[s] != ignore_index)
            & (y[d] != ignore_index)
        )
        gt_b = y[s[u_mask]] != y[d[u_mask]]
        pr_b = p[s[u_mask]] != p[d[u_mask]]
        b_tp += int(np.sum(gt_b & pr_b))
        b_fp += int(np.sum((~gt_b) & pr_b))
        b_fn += int(np.sum(gt_b & (~pr_b)))

    bp = b_tp / max(b_tp + b_fp, 1)
    br = b_tp / max(b_tp + b_fn, 1)
    bf1 = (2 * bp * br / max(bp + br, 1e-12)) * 100.0

    return {
        "area_weighted": compute_metrics_from_cm(cm_area, class_names),
        "face_weighted": compute_metrics_from_cm(cm_face, class_names),
        "boundary": {
            "bF1": round(float(bf1), 2),
            "bPrec": round(float(bp * 100.0), 2),
            "bRec": round(float(br * 100.0), 2),
        },
    }


def _count_dual_components(
    labels: np.ndarray, edge_index: np.ndarray, target_class: int
) -> int:
    """Count same-class dual-graph connected components via Union-Find."""
    mask = labels == target_class
    nodes = np.nonzero(mask)[0]
    if len(nodes) == 0:
        return 0
    parent = np.arange(len(labels), dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    s, d = edge_index[0], edge_index[1]
    keep = (s < d) & mask[s] & mask[d]
    for u, v in zip(s[keep].tolist(), d[keep].tolist()):
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[rv] = ru
    roots = {_find(int(n)) for n in nodes}
    return len(roots)


def compute_geospatial_metrics(
    tiles: List[Dict],
    preds_by_name: Dict[str, np.ndarray],
    num_classes: int,
    class_names: List[str],
    foreground_start: int = 1,
    rings: Tuple[int, ...] = (1, 2, 3),
) -> Dict:
    """Compute downstream 3D geospatial continuity and surface-area diagnostics:
    - Multi-ring face-boundary F1 (1/2/3-ring dual-graph dilation bands)
    - Foreground topological fragmentation ratio (Frag_fg = predicted FG components / GT FG components, ideal = 1.0x)
    - Per-class 3D surface area inventory, total foreground area bias, and foreground area MAPE (%).
    """
    gt_area = np.zeros(num_classes, dtype=np.float64)
    pr_area = np.zeros(num_classes, dtype=np.float64)
    gt_comps = 0
    pr_comps = 0
    ring_acc = {k: {"tp_p": 0, "n_p": 0, "tp_g": 0, "n_g": 0} for k in rings}

    for t in tiles:
        y = t["labels"]
        p = preds_by_name[t["name"]]
        ar = t["areas"]
        ei = t["dual_edge_index"]
        n = len(y)
        valid = (y >= 0) & (y < num_classes)
        y_valid = np.where(valid, y, -1)
        p_valid = np.where(valid, p, -1)

        for c in range(num_classes):
            gt_area[c] += float(ar[valid & (y == c)].sum())
            pr_area[c] += float(ar[valid & (p == c)].sum())
            if c >= foreground_start:
                gt_comps += _count_dual_components(y_valid, ei, c)
                pr_comps += _count_dual_components(p_valid, ei, c)

        # Multi-ring face-boundary F1 via pure-NumPy dual-graph hop dilation
        if rings and ei.shape[1] > 0:
            s_all, d_all = ei[0], ei[1]
            u = (s_all < d_all) & valid[s_all] & valid[d_all]
            su, du = s_all[u], d_all[u]
            gt_e = y[su] != y[du]
            pr_e = p[su] != p[du]

            gt_bf = np.zeros(n, dtype=bool)
            pr_bf = np.zeros(n, dtype=bool)
            gt_bf[su[gt_e]] = True
            gt_bf[du[gt_e]] = True
            pr_bf[su[pr_e]] = True
            pr_bf[du[pr_e]] = True

            gt_dil = {1: gt_bf}
            pr_dil = {1: pr_bf}
            for r in range(2, max(rings) + 1):
                g_next = gt_dil[r - 1].copy()
                g_next[s_all[gt_dil[r - 1][d_all]]] = True
                g_next[d_all[gt_dil[r - 1][s_all]]] = True
                gt_dil[r] = g_next

                p_next = pr_dil[r - 1].copy()
                p_next[s_all[pr_dil[r - 1][d_all]]] = True
                p_next[d_all[pr_dil[r - 1][s_all]]] = True
                pr_dil[r] = p_next

            for k in rings:
                ring_acc[k]["tp_p"] += int(np.sum(pr_bf & gt_dil[k]))
                ring_acc[k]["n_p"] += int(np.sum(pr_bf))
                ring_acc[k]["tp_g"] += int(np.sum(gt_bf & pr_dil[k]))
                ring_acc[k]["n_g"] += int(np.sum(gt_bf))

    rel_errs = {}
    fg_abs_pct = []
    for c in range(foreground_start, num_classes):
        if gt_area[c] > 0:
            signed_pct = (pr_area[c] - gt_area[c]) / gt_area[c] * 100.0
            rel_errs[class_names[c]] = {
                "gt_m2": round(float(gt_area[c]), 1),
                "pred_m2": round(float(pr_area[c]), 1),
                "signed_rel_err_pct": round(float(signed_pct), 2),
            }
            fg_abs_pct.append(abs(signed_pct))

    fg_gt_tot = float(gt_area[foreground_start:].sum())
    fg_pr_tot = float(pr_area[foreground_start:].sum())
    fg_tot_rel_err = (
        round((fg_pr_tot - fg_gt_tot) / fg_gt_tot * 100.0, 2) if fg_gt_tot > 0 else None
    )

    ring_bf1 = {}
    for k in rings:
        bp = ring_acc[k]["tp_p"] / max(ring_acc[k]["n_p"], 1)
        br = ring_acc[k]["tp_g"] / max(ring_acc[k]["n_g"], 1)
        bf1 = 2.0 * bp * br / max(bp + br, 1e-12) * 100.0
        ring_bf1[f"ring{k}_bF1"] = round(float(bf1), 2)

    return {
        "ring_bf1": ring_bf1,
        "frag_fg": round(float(pr_comps / max(gt_comps, 1)), 2),
        "gt_fg_components": int(gt_comps),
        "pred_fg_components": int(pr_comps),
        "fg_total_gt_m2": round(fg_gt_tot, 1),
        "fg_total_pred_m2": round(fg_pr_tot, 1),
        "fg_total_rel_err_pct": fg_tot_rel_err,
        "fg_area_mape_pct": round(float(np.mean(fg_abs_pct)), 2) if fg_abs_pct else None,
        "per_component_area": rel_errs,
    }


# Backwards-compatible alias
compute_hbim_metrics = compute_geospatial_metrics


def _rotate_crop_z(crop: Dict[str, torch.Tensor], angle_rad: float) -> Dict[str, torch.Tensor]:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    R = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    item = dict(crop)
    item["coords"] = crop["coords"] @ R.T
    item["normals"] = crop["normals"] @ R.T
    g = crop["geom"].clone()
    g[:, 0:3] = g[:, 0:3] @ R.T
    g[:, 3:6] = g[:, 3:6] @ R.T
    item["geom"] = g
    if crop["edge_attr"].numel() > 0:
        ea = crop["edge_attr"].clone()
        ea[:, 0:3] = ea[:, 0:3] @ R.T
        item["edge_attr"] = ea
    return item


@torch.no_grad()
def predict_tile_full(
    model: nn.Module,
    tile: Dict,
    num_classes: int,
    crop_faces: int,
    device: torch.device,
    use_amp: bool = True,
    overlap_ratio: float = 0.25,
    tta_rots: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run 100%-coverage overlapping Morton-crop inference on a single tile.

    Returns ``(pred_labels, mean_probs)`` of shapes ``(F,)`` and ``(F, C)``.
    """
    model.eval()
    n_faces = len(tile["centroids"])
    morton = tile["morton"]
    prob_accum = np.zeros((n_faces, num_classes), dtype=np.float32)
    cnt_accum = np.zeros(n_faces, dtype=np.float32)

    if n_faces <= crop_faces:
        starts = [0]
        crop_spans = [np.arange(n_faces, dtype=np.int32)]
    else:
        step = max(int(crop_faces * (1.0 - overlap_ratio)), 1)
        starts = list(range(0, max(1, n_faces - crop_faces + 1), step))
        if starts[-1] + crop_faces < n_faces:
            starts.append(n_faces - crop_faces)
        crop_spans = [np.sort(morton[st : st + crop_faces]) for st in starts]

    for node_ids in crop_spans:
        crop = build_crop_tensors(tile, node_ids, augment=False)
        for r_k in range(tta_rots):
            item = (
                crop
                if r_k == 0
                else _rotate_crop_z(crop, 2.0 * math.pi * r_k / tta_rots)
            )
            batch = move_batch_to_device(collate_mesh_crops([item]), device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
                out = model(batch)
            probs = F.softmax(out["logits"].float(), dim=-1).cpu().numpy()
            prob_accum[node_ids] += probs
            cnt_accum[node_ids] += 1.0

    mean_probs = prob_accum / np.maximum(cnt_accum[:, None], 1.0)
    preds = np.argmax(mean_probs, axis=-1).astype(np.int64)
    return preds, mean_probs
