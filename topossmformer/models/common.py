"""Core building blocks: scatter primitives, GPU 3D space-filling curves, DropPath, and SwiGLU."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_scatter import scatter_add, scatter_max, scatter_mean, scatter_softmax
except ImportError:

    def scatter_add(
        src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None
    ) -> torch.Tensor:
        sz = int(index.max().item()) + 1 if dim_size is None else dim_size
        shape = list(src.shape)
        shape[dim] = sz
        idx = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src) if dim == 0 else index
        out = src.new_zeros(shape)
        return out.scatter_add_(dim, idx, src)

    def scatter_mean(
        src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None
    ) -> torch.Tensor:
        sz = int(index.max().item()) + 1 if dim_size is None else dim_size
        shape = list(src.shape)
        shape[dim] = sz
        idx = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src) if dim == 0 else index
        out = src.new_zeros(shape)
        out.scatter_reduce_(dim, idx, src, reduce="mean", include_self=False)
        return out

    def scatter_max(
        src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        sz = int(index.max().item()) + 1 if dim_size is None else dim_size
        shape = list(src.shape)
        shape[dim] = sz
        idx = index.view((-1,) + (1,) * (src.ndim - 1)).expand_as(src) if dim == 0 else index
        out = src.new_zeros(shape)
        out.scatter_reduce_(dim, idx, src, reduce="amax", include_self=False)
        return out, None

    def scatter_softmax(src: torch.Tensor, index: torch.Tensor, dim: int = 0) -> torch.Tensor:
        sz = int(index.max().item()) + 1
        mx = scatter_max(src, index, dim=dim, dim_size=sz)[0]
        e = torch.exp((src - mx[index]).clamp(max=0.0))
        denom = scatter_add(e, index, dim=dim, dim_size=sz).clamp(min=1e-12)
        return e / denom[index]


@torch.no_grad()
def _part1by2_10bit(n: torch.Tensor) -> torch.Tensor:
    n = n & 0x3FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


@torch.no_grad()
def _morton3d_encode(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return _part1by2_10bit(x) | (_part1by2_10bit(y) << 1) | (_part1by2_10bit(z) << 2)


@torch.no_grad()
def _hilbert3d_encode(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, bits: int = 10
) -> torch.Tensor:
    """Vectorized 3D Gray-code-based Skilling bit-interleaving encoder in pure PyTorch GPU ops.

    Note: Retains the legacy ``_hilbert3d_encode`` name and ``'hilbert'`` order key for exact
    checkpoint compatibility; because ``_morton3d_encode`` writes X to LSB, this implements a
    Gray-code-based space-filling serialization rather than a face-adjacent standard 3D Hilbert curve.
    """
    X = x.clone().to(torch.int64)
    Y = y.clone().to(torch.int64)
    Z = z.clone().to(torch.int64)
    M = 1 << (bits - 1)
    q = M
    while q > 1:
        p = q - 1
        m = (X & q) != 0
        X = torch.where(m, X ^ p, X)
        m = (Y & q) != 0
        t = (X ^ Y) & p
        X = torch.where(m, X ^ p, X ^ t)
        Y = torch.where(m, Y, Y ^ t)
        m = (Z & q) != 0
        t = (X ^ Z) & p
        X = torch.where(m, X ^ p, X ^ t)
        Z = torch.where(m, Z, Z ^ t)
        q >>= 1
    Y = Y ^ X
    Z = Z ^ Y
    t = torch.zeros_like(X)
    q = M
    while q > 1:
        m = (Z & q) != 0
        t = torch.where(m, t ^ (q - 1), t)
        q >>= 1
    X = X ^ t
    Y = Y ^ t
    Z = Z ^ t
    return _morton3d_encode(X, Y, Z)


@torch.no_grad()
def serialize_points(
    grid_coords: torch.Tensor,
    batch: torch.Tensor,
    order: str = "hilbert",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Order 3D integer coordinates per batch along a space-filling curve.

    Supported order keys: ``'hilbert'`` and ``'hilbert-trans'`` (Gray-code-based Skilling
    serialization and its XY transpose, retained under legacy keys for checkpoint compatibility),
    ``'z'``, and ``'z-trans'``.
    Returns ``(sort_idx, inv_idx)`` such that ``x[sort_idx][inv_idx] == x``.
    """
    g = grid_coords.to(torch.int64)
    g_norm = torch.empty_like(g)
    for b in batch.unique(sorted=True):
        m = batch == b
        gb = g[m]
        gb = gb - gb.min(dim=0, keepdim=True).values
        gmax_b = gb.max(dim=0, keepdim=True).values.clamp(min=1)
        if (gmax_b > 1023).any():
            gb = (gb.float() / gmax_b.float() * 1023.0).long().clamp(0, 1023)
        g_norm[m] = gb
    x, y, z = g_norm[:, 0], g_norm[:, 1], g_norm[:, 2]
    if order == "z":
        code = _morton3d_encode(x, y, z)
    elif order == "z-trans":
        code = _morton3d_encode(y, x, z)
    elif order == "hilbert":
        code = _hilbert3d_encode(x, y, z, bits=10)
    elif order == "hilbert-trans":
        code = _hilbert3d_encode(y, x, z, bits=10)
    else:
        raise ValueError(f"Unknown space-filling curve order: {order!r}")
    key = (batch.to(torch.int64) << 32) | code
    sort_idx = torch.argsort(key, stable=True)
    inv_idx = torch.empty_like(sort_idx)
    inv_idx[sort_idx] = torch.arange(len(sort_idx), device=sort_idx.device)
    return sort_idx, inv_idx


class DropPath(nn.Module):
    """Per-sample stochastic depth (drop path)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = torch.empty(
            (x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device
        ).bernoulli_(keep)
        return x * mask / keep


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        h = hidden_dim or int(dim * 2.5)
        self.w12 = nn.Linear(dim, h * 2)
        self.w3 = nn.Linear(h, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))
