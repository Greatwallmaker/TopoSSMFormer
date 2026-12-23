"""Geometry-Gated Bidirectional Chunked State Space Duality (Bi-SSD) and
Crop-Wide SO(2)-Invariant Geometric Self-Attention (GlobalSceneGeoAttn).
"""

from __future__ import annotations

import math
import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .common import DropPath, SwiGLU, serialize_points


def _chunked_ssd_scan(
    x_seq: torch.Tensor,
    B_seq: torch.Tensor,
    C_seq: torch.Tensor,
    log_a: torch.Tensor,
    D_skip: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact parallel chunked matrix-state SSD with Hillis-Steele O(C log C) inter-chunk scan.

    Args:
        x_seq: ``(M, H, d_h)`` value sequence.
        B_seq: ``(M, H, N_s)`` input projection sequence.
        C_seq: ``(M, H, N_s)`` output projection sequence.
        log_a: ``(M, H)`` non-positive log-decay sequence.
        D_skip: ``(H,)`` residual skip gain per head.
        chunk_size: Intra-chunk length ``L``.

    Executed in FP32 for numerical stability under BF16 mixed precision.
    """
    orig_dtype = x_seq.dtype
    M, H, d_h = x_seq.shape
    N_s = B_seq.shape[-1]
    L = chunk_size
    n_c = (M + L - 1) // L
    P = n_c * L
    pad = P - M

    x_f = x_seq.float()
    B_f = B_seq.float()
    C_f = C_seq.float()
    la_f = log_a.float().clamp(min=-12.0, max=-1e-4)

    if pad > 0:
        x_f = F.pad(x_f, (0, 0, 0, 0, 0, pad))
        B_f = F.pad(B_f, (0, 0, 0, 0, 0, pad))
        C_f = F.pad(C_f, (0, 0, 0, 0, 0, pad))
        la_f = F.pad(la_f, (0, 0, 0, pad), value=-12.0)

    Xc = x_f.view(n_c, L, H, d_h).permute(0, 2, 1, 3)
    Bc = B_f.view(n_c, L, H, N_s).permute(0, 2, 1, 3)
    Cc = C_f.view(n_c, L, H, N_s).permute(0, 2, 1, 3)
    lac = la_f.view(n_c, L, H).permute(0, 2, 1)

    A = torch.cumsum(lac, dim=-1)

    # 1. Intra-chunk causal decay matrix M_ij = exp(A_i - A_j) for j <= i
    tril = torch.tril(torch.ones(L, L, device=x_seq.device, dtype=torch.bool))
    diff = (A.unsqueeze(-1) - A.unsqueeze(-2)).clamp(max=0.0)
    M_decay = torch.where(tril[None, None, :, :], torch.exp(diff), torch.zeros_like(diff))
    CB = torch.matmul(Cc, Bc.transpose(-1, -2)) * M_decay
    Y_intra = torch.matmul(CB, Xc)

    # 2. Chunk summary states S_c and total chunk decays gamma_c
    decay_to_end = torch.exp((A[:, :, -1:] - A).clamp(max=0.0))
    B_scaled = Bc * decay_to_end.unsqueeze(-1)
    S_c = torch.matmul(B_scaled.transpose(-1, -2), Xc)
    gamma_c = torch.exp(A[:, :, -1].clamp(min=-20.0, max=0.0))

    # 3. Exact Hillis-Steele parallel associative prefix scan across C chunks
    if n_c > 1:
        g_scan = gamma_c
        s_scan = S_c
        step = 1
        while step < n_c:
            g_tail = g_scan[step:]
            s_upd = g_tail[:, :, None, None] * s_scan[:-step] + s_scan[step:]
            g_upd = g_tail * g_scan[:-step]
            s_scan = torch.cat([s_scan[:step], s_upd], dim=0)
            g_scan = torch.cat([g_scan[:step], g_upd], dim=0)
            step <<= 1
        H_prev = torch.cat([torch.zeros_like(S_c[:1]), s_scan[:-1]], dim=0)
    else:
        H_prev = torch.zeros_like(S_c)

    # 4. Inter-chunk propagation
    decay_from_start = torch.exp(A.clamp(min=-20.0, max=0.0))
    Y_inter = torch.matmul(Cc, H_prev) * decay_from_start.unsqueeze(-1)

    Y = (Y_intra + Y_inter).permute(0, 2, 1, 3).reshape(P, H, d_h)[:M]
    Y = Y + D_skip.float()[None, :, None] * x_seq.float()
    return Y.to(orig_dtype)


class DihedralGatedBiSSD(nn.Module):
    """Bidirectional Geometry-Gated State Space Duality (Bi-SSD) with crease state reset."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        state_dim: int = 16,
        chunk_size: int = 64,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.state_dim = state_dim
        self.chunk_size = chunk_size

        self.in_proj = nn.Linear(dim, dim * 2)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

        proj_out = num_heads * (2 * state_dim + 1)
        self.fwd_params = nn.Linear(dim, proj_out)
        self.bwd_params = nn.Linear(dim, proj_out)
        self.D_fwd = nn.Parameter(torch.ones(num_heads))
        self.D_bwd = nn.Parameter(torch.ones(num_heads))

        # 6-D consecutive-token geometric discontinuity -> non-negative per-head state reset
        self.geo_gate = nn.Sequential(
            nn.Linear(6, num_heads * 2),
            nn.GELU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        nn.init.constant_(self.geo_gate[-1].bias, -2.0)

        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def _compute_geo_discontinuity(
        self,
        coords_s: torch.Tensor,
        normals_s: torch.Tensor,
        rgb_s: torch.Tensor,
        batch_s: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Compute 6-D consecutive-token discontinuity [dihedral, dist, dz, |dz|, d_rgb, batch_brk]."""
        M = coords_s.shape[0]
        if M <= 1:
            return coords_s.new_zeros((M, 6))
        dp = coords_s[1:] - coords_s[:-1]
        dist = torch.log1p(dp.norm(dim=-1, keepdim=True) / max(scale, 1e-3))
        dz = (dp[:, 2:3] / max(scale, 1e-3)).clamp(-5.0, 5.0)
        dz_abs = dz.abs()
        dihedral = (1.0 - (normals_s[1:] * normals_s[:-1]).sum(dim=-1, keepdim=True)).clamp(
            0.0, 2.0
        )
        col_diff = (rgb_s[1:] - rgb_s[:-1]).norm(dim=-1, keepdim=True)
        brk = (batch_s[1:] != batch_s[:-1]).to(coords_s.dtype).unsqueeze(-1)
        d = torch.cat([dihedral, dist, dz, dz_abs, col_diff, brk], dim=-1)
        d0 = coords_s.new_zeros((1, 6))
        d0[0, 5] = 1.0
        return torch.cat([d0, d], dim=0)

    def forward(
        self,
        x_s: torch.Tensor,
        coords_s: torch.Tensor,
        normals_s: torch.Tensor,
        rgb_s: torch.Tensor,
        batch_s: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        M, C = x_s.shape
        H, dh, Ns = self.num_heads, self.head_dim, self.state_dim

        u, z = self.in_proj(x_s).chunk(2, dim=-1)
        if M <= 1 or batch_s[0] == batch_s[-1]:
            u = F.silu(self.dw_conv(u.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1))
        else:
            splits = (torch.nonzero(batch_s[1:] != batch_s[:-1], as_tuple=False).flatten() + 1).tolist()
            bounds = [0] + splits + [M]
            u_parts = [
                self.dw_conv(u[st:ed].transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
                for st, ed in zip(bounds[:-1], bounds[1:])
            ]
            u = F.silu(torch.cat(u_parts, dim=0))
        x_h = u.view(M, H, dh)

        pf = self.fwd_params(u).view(M, H, 2 * Ns + 1)
        Bf, Cf, dtf = pf[..., :Ns], pf[..., Ns : 2 * Ns], pf[..., -1]
        Bf = Bf / math.sqrt(Ns)
        Cf = Cf / math.sqrt(Ns)
        log_a_f = -F.softplus(dtf - 2.0)

        pb = self.bwd_params(u).view(M, H, 2 * Ns + 1)
        Bb, Cb, dtb = pb[..., :Ns], pb[..., Ns : 2 * Ns], pb[..., -1]
        Bb = Bb / math.sqrt(Ns)
        Cb = Cb / math.sqrt(Ns)
        log_a_b = -F.softplus(dtb - 2.0)

        brk_f = torch.zeros(M, 1, device=x_s.device, dtype=torch.bool)
        if M > 1:
            brk_f[1:, 0] = batch_s[1:] != batch_s[:-1]
        brk_b = torch.zeros(M, 1, device=x_s.device, dtype=torch.bool)
        if M > 1:
            brk_b[:-1, 0] = batch_s[:-1] != batch_s[1:]

        d_fwd = self._compute_geo_discontinuity(coords_s, normals_s, rgb_s, batch_s, scale)
        reset_f = F.softplus(self.geo_gate(d_fwd))
        log_a_f = log_a_f - reset_f

        d_bwd = torch.zeros_like(d_fwd)
        if M > 1:
            d_bwd[:-1] = d_fwd[1:]
            d_bwd[:-1, 2] = -d_fwd[1:, 2]
        d_bwd[-1, 5] = 1.0
        reset_b = F.softplus(self.geo_gate(d_bwd))
        log_a_b = log_a_b - reset_b

        log_a_f = torch.where(brk_f, torch.full_like(log_a_f, -12.0), log_a_f)
        log_a_b = torch.where(brk_b, torch.full_like(log_a_b, -12.0), log_a_b)

        if self.training and x_h.requires_grad:
            y_f = grad_checkpoint(
                _chunked_ssd_scan,
                x_h,
                Bf,
                Cf,
                log_a_f,
                self.D_fwd,
                self.chunk_size,
                use_reentrant=False,
            )
            y_b = grad_checkpoint(
                _chunked_ssd_scan,
                x_h.flip(0),
                Bb.flip(0),
                Cb.flip(0),
                log_a_b.flip(0),
                self.D_bwd,
                self.chunk_size,
                use_reentrant=False,
            ).flip(0)
        else:
            y_f = _chunked_ssd_scan(x_h, Bf, Cf, log_a_f, self.D_fwd, self.chunk_size)
            y_b = _chunked_ssd_scan(
                x_h.flip(0), Bb.flip(0), Cb.flip(0), log_a_b.flip(0), self.D_bwd, self.chunk_size
            ).flip(0)

        y = (y_f + y_b).reshape(M, C) * 0.5
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class VolumetricGeoSSMBlock(nn.Module):
    """Multi-order geometry-gated Bi-SSD residual block operating on SparseConvTensors (4v/8v/16v)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        order: str = "hilbert",
        state_dim: int = 16,
        chunk_size: int = 64,
        drop_path: float = 0.1,
    ):
        super().__init__()
        self.order = order
        self.norm1 = nn.LayerNorm(dim)
        self.ssm = DihedralGatedBiSSD(
            dim=dim,
            num_heads=num_heads,
            state_dim=state_dim,
            chunk_size=chunk_size,
        )
        self.ls1 = nn.Parameter(torch.full((dim,), 0.5))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, int(dim * 2.0))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.5))
        self.dp = DropPath(drop_path)

    def forward(
        self,
        sp: spconv.SparseConvTensor,
        geo_coords: torch.Tensor,
        geo_normals: torch.Tensor,
        geo_rgb: torch.Tensor,
        scale: float,
    ) -> spconv.SparseConvTensor:
        h = sp.features
        batch = sp.indices[:, 0].long()
        grid_coord = sp.indices[:, 1:4].long()
        sort_idx, inv_idx = serialize_points(grid_coord, batch, self.order)

        x_s = self.norm1(h)[sort_idx]
        y_s = self.ssm(
            x_s,
            geo_coords[sort_idx],
            geo_normals[sort_idx],
            geo_rgb[sort_idx],
            batch[sort_idx],
            scale,
        )

        h = h + self.dp(self.ls1 * y_s[inv_idx])
        h = h + self.dp(self.ls2 * self.ffn(self.norm2(h)))
        return sp.replace_feature(h)


class GlobalSceneGeoAttn(nn.Module):
    """All-pairs crop-wide multi-head self-attention at the coarsest 16v bottleneck with
    SO(2)-invariant 3D relative geometry bias [log(1+d_xy), dz, log(1+d_3d), n_i . n_j].
    """

    def __init__(self, dim: int, num_heads: int = 8, drop_path: float = 0.15):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Sequential(
            nn.Linear(4, num_heads * 2),
            nn.GELU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        nn.init.zeros_(self.rel_bias[-1].weight)
        nn.init.zeros_(self.rel_bias[-1].bias)
        self.ls1 = nn.Parameter(torch.full((dim,), 0.25))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, int(dim * 2.0))
        self.ls2 = nn.Parameter(torch.full((dim,), 0.25))
        self.dp = DropPath(drop_path)

    def forward(
        self,
        sp: spconv.SparseConvTensor,
        coords: torch.Tensor,
        normals: torch.Tensor,
        scale: float,
        batch_size: int,
    ) -> spconv.SparseConvTensor:
        h = sp.features
        b = sp.indices[:, 0].long()
        x = self.norm1(h)
        qkv = self.qkv(x).view(-1, 3, self.num_heads, self.head_dim)
        q_all, k_all, v_all = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        out_all = torch.empty_like(h)
        norm_scale = max(scale * 4.0, 1e-3)
        for bi in range(batch_size):
            mask = b == bi
            if not mask.any():
                continue
            qi = q_all[mask].transpose(0, 1).unsqueeze(0)
            ki = k_all[mask].transpose(0, 1).unsqueeze(0)
            vi = v_all[mask].transpose(0, 1).unsqueeze(0)
            ci = coords[mask]
            ni = normals[mask]

            diff = ci.unsqueeze(1) - ci.unsqueeze(0)
            d_xy = torch.log1p(
                (diff[..., :2].square().sum(dim=-1, keepdim=True) + 1e-8).sqrt() / norm_scale
            )
            dz = (diff[..., 2:3] / norm_scale).clamp(-4.0, 4.0)
            d_3d = torch.log1p(
                (diff.square().sum(dim=-1, keepdim=True) + 1e-8).sqrt() / norm_scale
            )
            n_dot = (ni @ ni.transpose(0, 1)).unsqueeze(-1)
            rel_geo = torch.cat([d_xy, dz, d_3d, n_dot], dim=-1).to(qi.dtype)
            bias = self.rel_bias(rel_geo).permute(2, 0, 1).unsqueeze(0).to(qi.dtype)

            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=bias)
            out_all[mask] = yi.squeeze(0).transpose(0, 1).reshape(-1, self.dim).to(out_all.dtype)

        h = h + self.dp(self.ls1 * self.proj(out_all))
        h = h + self.dp(self.ls2 * self.ffn(self.norm2(h)))
        return sp.replace_feature(h)
