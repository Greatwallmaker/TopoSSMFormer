"""Bi-Resolution Full-Face Dual-Topology Stream (Bi-Res).

Combines exact mesh dual-graph edge message passing with local serialized window
multi-head self-attention directly on full-resolution triangle faces, preserving
sub-voxel structures thinner than the base volumetric grid.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .common import DropPath, SwiGLU, scatter_mean


class DualEdgeResBlock(nn.Module):
    """Anisotropic residual message passing on the exact shared-edge mesh dual graph."""

    def __init__(self, dim: int, edge_dim: int = 7, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.w_src = nn.Linear(dim, dim)
        self.w_diff = nn.Linear(dim, dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, dim)
        self.w_gate = nn.Sequential(
            nn.Linear(edge_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
        )
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, dim * 2)
        self.ls1 = nn.Parameter(torch.full((dim,), 0.5))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.5))
        self.drop_path = DropPath(drop_path)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() > 0:
            x = self.norm1(h)
            src, dst = edge_index[0], edge_index[1]
            hs = self.w_src(x)
            hd = self.w_diff(x)
            e_emb = self.w_edge(edge_attr)
            e_gate = torch.sigmoid(self.w_gate(edge_attr))
            msg = F.gelu(hs[src] + (hd[dst] - hd[src]) + e_emb) * e_gate
            agg = scatter_mean(msg, dst, dim=0, dim_size=h.shape[0])
            h = h + self.drop_path(self.ls1 * self.proj(agg))
        h = h + self.drop_path(self.ls2 * self.ffn(self.norm2(h)))
        return h


class SerializedWindowFlashAttn(nn.Module):
    """Local serialized multi-head scaled dot-product attention with 3D relative position encoding."""

    def __init__(
        self, dim: int, num_heads: int = 4, patch_size: int = 256, attn_drop: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.patch_size = patch_size
        self.attn_drop = attn_drop
        self.qkv = nn.Linear(dim, dim * 3)
        self.rpe = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.proj = nn.Linear(dim, dim)

    def _forward_single(
        self,
        x_s: torch.Tensor,
        coords_s: torch.Tensor,
        normals_s: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        M, C = x_s.shape
        W = min(self.patch_size, M)
        n_win = (M + W - 1) // W
        P = n_win * W
        pad = P - M

        if pad == 0:
            c_win = coords_s.view(n_win, W, 3)
            c_rel = (c_win - c_win.mean(dim=1, keepdim=True)) / max(scale * 4.0, 1e-3)
            pos_in = torch.cat([c_rel.reshape(M, 3), normals_s], dim=-1)
            x_in = x_s + self.rpe(pos_in)

            qkv = (
                self.qkv(x_in)
                .view(n_win, W, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0
            )
            out = out.permute(0, 2, 1, 3).reshape(M, C)
            return self.proj(out)

        c_pad = F.pad(coords_s, (0, 0, 0, pad))
        n_pad = F.pad(normals_s, (0, 0, 0, pad))
        c_win = c_pad.view(n_win, W, 3)
        valid = torch.ones((n_win, W), device=x_s.device, dtype=torch.bool)
        valid[-1, W - pad :] = False
        valid_f = valid.to(c_win.dtype).unsqueeze(-1)
        c_mean = (c_win * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        c_rel = (c_win - c_mean) / max(scale * 4.0, 1e-3)
        pos_in = torch.cat([c_rel.reshape(P, 3), n_pad], dim=-1)[:M]
        x_in = x_s + self.rpe(pos_in)

        qkv = F.pad(self.qkv(x_in), (0, 0, 0, pad))
        qkv = qkv.view(n_win, W, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = valid[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.permute(0, 2, 1, 3).reshape(P, C)[:M]
        return self.proj(out)

    def forward(
        self,
        x_s: torch.Tensor,
        coords_s: torch.Tensor,
        normals_s: torch.Tensor,
        scale: float,
        batch_s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        M = x_s.shape[0]
        if batch_s is None or M <= 1 or batch_s[0] == batch_s[-1]:
            return self._forward_single(x_s, coords_s, normals_s, scale)
        splits = (torch.nonzero(batch_s[1:] != batch_s[:-1], as_tuple=False).flatten() + 1).tolist()
        bounds = [0] + splits + [M]
        parts = [
            self._forward_single(x_s[st:ed], coords_s[st:ed], normals_s[st:ed], scale)
            for st, ed in zip(bounds[:-1], bounds[1:])
        ]
        return torch.cat(parts, dim=0)


class FullResDualWindowBlock(nn.Module):
    """Fuses exact dual-graph message passing with serialized window attention on full-res faces."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        patch_size: int = 256,
        edge_dim: int = 7,
        order: str = "hilbert",
        drop_path: float = 0.05,
    ):
        super().__init__()
        self.order = order
        self.edge_blk = DualEdgeResBlock(dim, edge_dim=edge_dim, drop_path=drop_path)
        self.norm = nn.LayerNorm(dim)
        self.attn = SerializedWindowFlashAttn(dim, num_heads=num_heads, patch_size=patch_size)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.ls = nn.Parameter(torch.full((dim,), 0.5))
        self.dp = DropPath(drop_path)

    def _core(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        normals: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        sort_idx: torch.Tensor,
        inv_idx: torch.Tensor,
        scale: float,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_e = self.edge_blk(h, edge_index, edge_attr)
        x_s = self.norm(h)[sort_idx]
        batch_s = batch[sort_idx] if batch is not None else None
        h_a = self.attn(x_s, coords[sort_idx], normals[sort_idx], scale, batch_s=batch_s)[inv_idx]
        g = self.gate(torch.cat([h_e, h_a], dim=-1))
        fused = g * h_e + (1.0 - g) * h_a
        return h + self.dp(self.ls * (fused - h))

    def forward(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        normals: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        sort_idx: torch.Tensor,
        inv_idx: torch.Tensor,
        scale: float,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training and h.requires_grad:
            return grad_checkpoint(
                lambda x: self._core(
                    x, coords, normals, edge_index, edge_attr, sort_idx, inv_idx, scale, batch=batch
                ),
                h,
                use_reentrant=False,
            )
        return self._core(
            h, coords, normals, edge_index, edge_attr, sort_idx, inv_idx, scale, batch=batch
        )
