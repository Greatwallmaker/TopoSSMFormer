"""Unified multi-objective loss for textured mesh semantic segmentation.

Combines:
  - Area-modulated smooth-class-weighted cross-entropy (bounded area weight in [0.25, 4.0])
  - Area-modulated multi-class soft Dice loss (weight 0.5)
  - Auxiliary volumetric head cross-entropy (weight 0.25)
  - Shared-edge semantic boundary binary cross-entropy with pos_weight=4.0 (weight 0.25)
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedMeshLoss(nn.Module):
    """Multi-task face segmentation and shared-edge boundary supervision loss."""

    def __init__(
        self,
        num_classes: int,
        class_weights: np.ndarray | torch.Tensor,
        ignore_index: int = -1,
        dice_weight: float = 0.5,
        aux_weight: float = 0.25,
        edge_weight: float = 0.25,
        edge_pos_weight: float = 4.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.dice_weight = float(dice_weight)
        self.aux_weight = float(aux_weight)
        self.edge_weight = float(edge_weight)
        self.edge_pos_weight = float(edge_pos_weight)
        cw = (
            class_weights.clone().detach().float()
            if isinstance(class_weights, torch.Tensor)
            else torch.tensor(class_weights, dtype=torch.float32)
        )
        self.register_buffer("class_weights", cw)

    def forward(
        self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        logits = out["logits"].float()
        labels = batch["labels"]
        areas = batch["areas"].float()

        valid = (labels >= 0) & (labels < self.num_classes) & (labels != self.ignore_index)
        if not valid.any():
            zero = logits.sum() * 0.0
            return {"loss": zero, "ce": zero, "dice": zero}

        lv = logits[valid]
        yv = labels[valid]
        av = areas[valid]

        # Bounded square-root area modulation [0.25, 4.0]
        aw = (av / av.mean().clamp(min=1e-6)).sqrt().clamp(0.25, 4.0)
        ce_per = F.cross_entropy(lv, yv, weight=self.class_weights, reduction="none")
        loss_ce = (ce_per * aw).sum() / aw.sum().clamp(min=1e-6)

        # Area-modulated multi-class soft Dice over present classes
        probs = F.softmax(lv, dim=-1)
        one_hot = F.one_hot(yv, num_classes=self.num_classes).float()
        inter = (probs * one_hot * aw.unsqueeze(-1)).sum(dim=0)
        denom = ((probs + one_hot) * aw.unsqueeze(-1)).sum(dim=0)
        present = one_hot.sum(dim=0) > 0
        dice_per = 1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)
        loss_dice = dice_per[present].mean() if present.any() else logits.sum() * 0.0

        total = loss_ce + self.dice_weight * loss_dice
        res: Dict[str, torch.Tensor] = {
            "loss": total,
            "ce": loss_ce.detach(),
            "dice": loss_dice.detach(),
        }

        if "aux_logits" in out and self.aux_weight > 0.0:
            aux_lv = out["aux_logits"].float()[valid]
            aux_ce = (
                F.cross_entropy(aux_lv, yv, weight=self.class_weights, reduction="none") * aw
            ).sum() / aw.sum().clamp(min=1e-6)
            total = total + self.aux_weight * aux_ce
            res["loss"] = total
            res["aux"] = aux_ce.detach()

        if "edge_logits" in out and self.edge_weight > 0.0 and batch["edge_index"].numel() > 0:
            ei = batch["edge_index"]
            ys, yd = labels[ei[0]], labels[ei[1]]
            e_valid = (
                (ys >= 0)
                & (yd >= 0)
                & (ys != self.ignore_index)
                & (yd != self.ignore_index)
            )
            if e_valid.any():
                e_tgt = (ys[e_valid] != yd[e_valid]).float()
                e_log = out["edge_logits"].float()[e_valid]
                pos_w = torch.tensor(self.edge_pos_weight, device=e_log.device)
                loss_edge = F.binary_cross_entropy_with_logits(e_log, e_tgt, pos_weight=pos_w)
                total = total + self.edge_weight * loss_edge
                res["loss"] = total
                res["edge"] = loss_edge.detach()

        return res
