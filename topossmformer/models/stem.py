"""Inclination-Disentangled Crease Stem with Z-Rotation-Invariant Routing and Alignment Cues.

Separates horizontal (|n_z| > 0.7071) and vertical (|n_z| <= 0.7071) mesh faces into
disjoint attentive pooling slots per base voxel alongside SO(3)-invariant intra-voxel
normal dispersion (1 - ||mean(n)||), and modulates voxel-to-face unpooling strictly via
SO(2)-invariant alignment cues [n_z, |n_z|, n_f . n_v, |n_z,f - n_z,v|].
"""

from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn as nn

from .common import scatter_add, scatter_max, scatter_mean, scatter_softmax


class InclinationCreaseStem(nn.Module):
    """Inclination-disentangled crease bridge using Z-rotation-invariant routing and alignment cues."""

    def __init__(self, face_dim: int = 64, vox_dim: int = 48):
        super().__init__()
        self.face_dim = face_dim
        self.att_score = nn.Linear(face_dim, 1)
        # 2 SO(2)-invariant slots (horizontal, vertical) + global max + 3 crease scalars (occ_h, occ_v, disp)
        in_dim = face_dim * 3 + 3
        self.proj = nn.Sequential(
            nn.Linear(in_dim, vox_dim),
            nn.LayerNorm(vox_dim),
            nn.GELU(),
        )
        # Residual SO(2)-invariant inclination-conditioned unpooling gate (initialized at identity)
        self.unpool_gate = nn.Sequential(
            nn.Linear(vox_dim + face_dim + 4, vox_dim),
            nn.LayerNorm(vox_dim),
            nn.GELU(),
            nn.Linear(vox_dim, vox_dim),
        )
        nn.init.zeros_(self.unpool_gate[-1].weight)
        nn.init.zeros_(self.unpool_gate[-1].bias)
        self.unpool_fuse = nn.Sequential(
            nn.Linear(vox_dim + face_dim, face_dim),
            nn.LayerNorm(face_dim),
            nn.GELU(),
        )

    def voxelize_and_pool(
        self,
        h0: torch.Tensor,
        coords: torch.Tensor,
        normals: torch.Tensor,
        rgb: torch.Tensor,
        batch: torch.Tensor,
        voxel_size: float,
        batch_size: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        List[int],
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        gmin = scatter_max(-coords, batch, dim=0, dim_size=batch_size)[0] * -1.0
        q = torch.floor((coords - gmin[batch]) / voxel_size).long().clamp(min=0)
        key = (
            (batch.long() << 48)
            | ((q[:, 0] & 0xFFFF) << 32)
            | ((q[:, 1] & 0xFFFF) << 16)
            | (q[:, 2] & 0xFFFF)
        )
        uniq, inv = torch.unique(key, sorted=True, return_inverse=True)
        M = uniq.shape[0]

        b_out = (uniq >> 48).to(torch.int32)
        qx = ((uniq >> 32) & 0xFFFF).to(torch.int32)
        qy = ((uniq >> 16) & 0xFFFF).to(torch.int32)
        qz = (uniq & 0xFFFF).to(torch.int32)
        sp_indices = torch.stack([b_out, qx, qy, qz], dim=-1).contiguous()
        sp_shape = [
            max(((int(qx.max().item()) + 2 + 15) // 16) * 16, 16),
            max(((int(qy.max().item()) + 2 + 15) // 16) * 16, 16),
            max(((int(qz.max().item()) + 2 + 15) // 16) * 16, 16),
        ]

        f_max = scatter_max(h0, inv, dim=0, dim_size=M)[0]
        c_vox = scatter_mean(coords, inv, dim=0, dim_size=M)
        n_raw = scatter_mean(normals, inv, dim=0, dim_size=M)
        n_norm = n_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        n_vox = n_raw / n_norm
        r_vox = scatter_mean(rgb, inv, dim=0, dim_size=M)

        # Strictly SO(2)-invariant 45-degree inclination split (cos 45 deg = 0.7071)
        nz_abs = normals[:, 2].abs()
        orient = (nz_abs <= 0.7071).long()  # 0 = horizontal/planar, 1 = vertical/steep
        slot_idx = inv * 2 + orient
        w_att = scatter_softmax(self.att_score(h0).squeeze(-1), slot_idx, dim=0)
        slot_feat = scatter_add(h0 * w_att.unsqueeze(-1), slot_idx, dim=0, dim_size=M * 2)
        slot_feat = slot_feat.view(M, 2 * self.face_dim)

        ones = h0.new_ones((h0.shape[0],))
        occ = scatter_add(ones, slot_idx, dim=0, dim_size=M * 2).view(M, 2)
        occ = occ / occ.sum(dim=-1, keepdim=True).clamp(min=1.0)
        crease_disp = (1.0 - n_norm.clamp(max=1.0)).to(h0.dtype)
        vox_feat = self.proj(torch.cat([slot_feat, f_max, occ, crease_disp], dim=-1))

        return vox_feat, sp_indices, sp_shape, inv, q, (c_vox, n_vox, r_vox)

    def unpool_to_faces(
        self,
        vox_feat: torch.Tensor,
        h0: torch.Tensor,
        normals: torch.Tensor,
        n_vox: torch.Tensor,
        inv: torch.Tensor,
    ) -> torch.Tensor:
        up = vox_feat[inv]
        nv = n_vox[inv]
        nz_f = normals[:, 2:3]
        nz_abs = nz_f.abs()
        dot_nv = (normals * nv).sum(dim=-1, keepdim=True)
        dz_nv = (nz_f - nv[:, 2:3]).abs()
        n_inv = torch.cat([nz_f, nz_abs, dot_nv, dz_nv], dim=-1).to(up.dtype)
        mod = 1.0 + 0.5 * torch.tanh(self.unpool_gate(torch.cat([up, h0, n_inv], dim=-1)))
        up = up * mod
        return self.unpool_fuse(torch.cat([up, h0], dim=-1))
