"""Perona-Malik-Inspired Zero-Flux Boundary-Gated Shared-Edge Refinement (BGSR).

Predicts semantic boundary probability p_ij on each directed shared mesh edge and performs
two-step feature diffusion plus bounded logit smoothing with the Neumann self-loop
denominator (1 + sum_{j -> i} (1 - p_ji)), attenuating cross-boundary mixing when all
incident edges of a thin one-face element carry high boundary probabilities.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn

from .common import scatter_add


class ZeroFluxBGSRHead(nn.Module):
    """Neumann self-loop boundary-gated shared-edge refinement head (BGSR)."""

    def __init__(self, dim: int, num_classes: int, edge_dim: int = 7):
        super().__init__()
        # Fallback classifier used only when an input crop contains zero shared edges
        self.coarse_cls = nn.Linear(dim, num_classes)
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + edge_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.diff_proj1 = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.diff_proj2 = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.alpha1 = nn.Parameter(torch.tensor(0.35))
        self.alpha2 = nn.Parameter(torch.tensor(0.25))
        self.logit_alpha = nn.Parameter(torch.tensor(0.15))
        self.final_cls = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, num_classes),
        )

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if edge_index.numel() == 0:
            return self.final_cls(h), None

        src, dst = edge_index[0], edge_index[1]
        N = h.shape[0]
        h_diff = torch.abs(h[dst] - h[src])
        h_sum = 0.5 * (h[dst] + h[src])
        e_in = torch.cat([h_diff, h_sum, edge_attr], dim=-1)
        edge_logits = self.edge_mlp(e_in).squeeze(-1)

        # Smoothness affinity a_ji = 1 - sigmoid(e_ji) in (0, 1); Neumann self-loop 1 + S_i >= 1
        aff = 1.0 - torch.sigmoid(edge_logits)
        denom = (1.0 + scatter_add(aff, dst, dim=0, dim_size=N)).unsqueeze(-1)

        # Two-step boundary-gated feature diffusion
        flux1 = scatter_add((h[src] - h[dst]) * aff.unsqueeze(-1), dst, dim=0, dim_size=N) / denom
        h = h + self.alpha1 * self.diff_proj1(flux1)

        flux2 = scatter_add((h[src] - h[dst]) * aff.unsqueeze(-1), dst, dim=0, dim_size=N) / denom
        h = h + self.alpha2 * self.diff_proj2(flux2)

        # Bounded boundary-gated logit refinement
        logits = self.final_cls(h)
        l_flux = (
            scatter_add((logits[src] - logits[dst]) * aff.unsqueeze(-1), dst, dim=0, dim_size=N)
            / denom
        )
        logits = logits + self.logit_alpha.clamp(0.0, 0.35) * l_flux
        return logits, edge_logits


# Backwards-compatible alias for earlier scripts
ZeroFluxBGSRv2Head = ZeroFluxBGSRHead
