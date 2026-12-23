"""D3-Equivariant Barycentric Triangular Texture Convolution (D3-BTTC).

Operates on the 15-point order-4 triangular barycentric lattice T_4 sampled inside
each mesh triangle's UV atlas, producing intra-face radiometric descriptors that are
mathematically invariant to arbitrary vertex-winding permutations in the dihedral group D_3.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def build_t4_lattice_topology() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct the 15-point T_4 triangular lattice normalized adjacency and 60 directed 1-ring edges."""
    pts = []
    for i in range(5):
        for j in range(5 - i):
            pts.append((i, j, 4 - i - j))
    src, dst = [], []
    adj = torch.zeros(15, 15, dtype=torch.float32)
    for p in range(15):
        for q in range(15):
            if p != q:
                dist = (
                    abs(pts[p][0] - pts[q][0])
                    + abs(pts[p][1] - pts[q][1])
                    + abs(pts[p][2] - pts[q][2])
                )
                if dist == 2:
                    src.append(p)
                    dst.append(q)
                    adj[p, q] = 1.0
    deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    adj_norm = adj / deg
    return (
        adj_norm,
        torch.tensor(src, dtype=torch.long),
        torch.tensor(dst, dtype=torch.long),
        deg.squeeze(-1),
    )


class BTTCLayer(nn.Module):
    """Single D3-equivariant triangular lattice convolution layer with isotropic absolute-gradient term."""

    def __init__(self, dim: int):
        super().__init__()
        self.w_self = nn.Linear(dim, dim)
        self.w_nbr = nn.Linear(dim, dim, bias=False)
        self.w_grad = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.5))

    def forward(
        self,
        u: torch.Tensor,
        adj_norm: torch.Tensor,
        e_src: torch.Tensor,
        e_dst: torch.Tensor,
        deg: torch.Tensor,
    ) -> torch.Tensor:
        nbr_mean = torch.einsum("pq,nqd->npd", adj_norm, u)
        diff = torch.abs(u[:, e_src, :] - u[:, e_dst, :])
        grad_sum = torch.zeros_like(u)
        grad_sum.index_add_(1, e_src, diff)
        grad_mean = grad_sum / deg[None, :, None]
        out = self.w_self(u) + self.w_nbr(nbr_mean) + self.w_grad(grad_mean)
        return u + self.gamma * F.gelu(self.norm(out))


class BTTCEncoder(nn.Module):
    """D3-Equivariant Barycentric Triangular Texture Convolution + Geometric Face Stem.

    Maps each face's 15-point T_4 RGB samples and 12-D intrinsic geometric descriptor
    into a vertex-permutation-invariant face embedding.
    """

    def __init__(self, geom_dim: int = 12, out_dim: int = 64, tex_dim: int = 24):
        super().__init__()
        adj_norm, e_src, e_dst, deg = build_t4_lattice_topology()
        self.register_buffer("adj_norm", adj_norm)
        self.register_buffer("e_src", e_src)
        self.register_buffer("e_dst", e_dst)
        self.register_buffer("deg", deg)
        # Four symmetry orbits of T_4 under the triangle dihedral group D_3 (|D_3| = 6)
        self.register_buffer("orb_core", torch.tensor([6, 7, 10], dtype=torch.long))
        self.register_buffer("orb_mid", torch.tensor([2, 9, 11], dtype=torch.long))
        self.register_buffer("orb_near", torch.tensor([1, 3, 5, 8, 12, 13], dtype=torch.long))
        self.register_buffer("orb_corner", torch.tensor([0, 4, 14], dtype=torch.long))

        self.tex_in = nn.Sequential(
            nn.Linear(9, tex_dim),
            nn.LayerNorm(tex_dim),
            nn.GELU(),
        )
        self.layer1 = BTTCLayer(tex_dim)
        self.layer2 = BTTCLayer(tex_dim)

        # Readout: global mean/std (2) + 4 D3 orbits (4) + radial contrast (1) + anisotropy (1)
        # plus raw RGB mean/std (6) + intrinsic face geometry (geom_dim)
        in_fuse = 8 * tex_dim + 6 + geom_dim
        self.fuse = nn.Sequential(
            nn.Linear(in_fuse, out_dim * 2),
            nn.LayerNorm(out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self, geom: torch.Tensor, rgb: torch.Tensor, bary15: torch.Tensor
    ) -> torch.Tensor:
        del rgb  # Retained in signature for API symmetry; D3-BTTC consumes full 15-pt bary15
        r, g, b = bary15[..., 0:1], bary15[..., 1:2], bary15[..., 2:3]
        opp_rg = r - g
        opp_yb = 0.5 * (r + g) - b
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        rgb_mean = bary15.mean(dim=1, keepdim=True)
        rgb_dev = bary15 - rgb_mean
        x9 = torch.cat([bary15, opp_rg, opp_yb, luma, rgb_dev], dim=-1)  # (N, 15, 9)

        u = self.tex_in(x9)
        adj = self.adj_norm.to(u.dtype)
        deg = self.deg.to(u.dtype)
        if self.training and u.requires_grad:
            u = grad_checkpoint(
                self.layer1, u, adj, self.e_src, self.e_dst, deg, use_reentrant=False
            )
            u = grad_checkpoint(
                self.layer2, u, adj, self.e_src, self.e_dst, deg, use_reentrant=False
            )
        else:
            u = self.layer1(u, adj, self.e_src, self.e_dst, deg)
            u = self.layer2(u, adj, self.e_src, self.e_dst, deg)

        # D3-invariant orbit-stratified pooling
        g_mean = u.mean(dim=1)
        g_std = u.var(dim=1, unbiased=False).add(1e-5).sqrt()
        o_core = u[:, self.orb_core, :].mean(dim=1)
        o_mid = u[:, self.orb_mid, :].mean(dim=1)
        o_near = u[:, self.orb_near, :].mean(dim=1)
        o_corner = u[:, self.orb_corner, :].mean(dim=1)
        rad_contrast = o_core - o_corner
        aniso_std = (
            u[:, self.orb_corner, :].var(dim=1, unbiased=False).add(1e-5).sqrt()
            + u[:, self.orb_mid, :].var(dim=1, unbiased=False).add(1e-5).sqrt()
        )
        raw_mean = rgb_mean.squeeze(1)
        raw_std = bary15.var(dim=1, unbiased=False).add(1e-5).sqrt()

        feat = torch.cat(
            [
                g_mean,
                g_std,
                o_core,
                o_mid,
                o_near,
                o_corner,
                rad_contrast,
                aniso_std,
                raw_mean,
                raw_std,
                geom,
            ],
            dim=-1,
        )
        return self.fuse(feat)
