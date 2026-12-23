"""Batch-Invariant Sparse 3D Volumetric Residual Block and Multi-Scale Geometry Alignment."""

from __future__ import annotations

from typing import Tuple
import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DropPath, scatter_mean


class VolumetricLNResBlock(nn.Module):
    """Sparse 3D Submanifold Residual Block with batch-invariant LayerNorm and DropPath."""

    def __init__(self, in_c: int, out_c: int, indice_key: str, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = spconv.SubMConv3d(
            in_c, out_c, 3, padding=1, bias=False, indice_key=indice_key
        )
        self.ln1 = nn.LayerNorm(out_c)
        self.conv2 = spconv.SubMConv3d(
            out_c, out_c, 3, padding=1, bias=False, indice_key=indice_key
        )
        self.ln2 = nn.LayerNorm(out_c)
        self.skip = nn.Linear(in_c, out_c, bias=False) if in_c != out_c else nn.Identity()
        self.dp = DropPath(drop_path)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.replace_feature(x.features.float())
            ident = self.skip(xf.features)
            out = self.conv1(xf)
            out = out.replace_feature(F.gelu(self.ln1(out.features)))
            out = self.conv2(out)
            out = out.replace_feature(F.gelu(self.dp(self.ln2(out.features)) + ident))
            return out


@torch.no_grad()
def pool_geo_by_spconv_indices(
    sp_child: spconv.SparseConvTensor,
    parent_indices: torch.Tensor,
    parent_coords: torch.Tensor,
    parent_normals: torch.Tensor,
    parent_rgb: torch.Tensor,
    stride: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align parent geometric attributes (coords, normals, rgb) to strided SparseConv3d voxels."""
    ch_idx = sp_child.indices.long()
    M_c = ch_idx.shape[0]
    p_idx = parent_indices.long()

    def _pack(idx: torch.Tensor) -> torch.Tensor:
        return (
            (idx[:, 0] << 48)
            | ((idx[:, 1] & 0xFFFF) << 32)
            | ((idx[:, 2] & 0xFFFF) << 16)
            | (idx[:, 3] & 0xFFFF)
        )

    ch_keys = _pack(ch_idx)
    ch_order = torch.argsort(ch_keys)
    ch_keys_s = ch_keys[ch_order]

    p_down = torch.stack(
        [
            p_idx[:, 0],
            p_idx[:, 1] // stride,
            p_idx[:, 2] // stride,
            p_idx[:, 3] // stride,
        ],
        dim=-1,
    )
    p_keys = _pack(p_down)
    pos = torch.searchsorted(ch_keys_s, p_keys).clamp(max=max(M_c - 1, 0))
    matched = ch_keys_s[pos] == p_keys
    ch_slot = ch_order[pos]

    if matched.any():
        m_slot = ch_slot[matched]
        c_out = scatter_mean(parent_coords[matched], m_slot, dim=0, dim_size=M_c)
        n_raw = scatter_mean(parent_normals[matched], m_slot, dim=0, dim_size=M_c)
        n_out = F.normalize(n_raw, dim=-1, eps=1e-6)
        r_out = scatter_mean(parent_rgb[matched], m_slot, dim=0, dim_size=M_c)
    else:
        c_out = ch_idx[:, 1:4].float()
        n_out = parent_normals.new_zeros((M_c, 3))
        n_out[:, 2] = 1.0
        r_out = parent_rgb.new_zeros((M_c, 3))
    return c_out, n_out, r_out
