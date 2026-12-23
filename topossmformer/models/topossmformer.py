"""TopoSSMFormer: Unified 31.95M-Parameter Scale-Hierarchical Face-Voxel Architecture
for Semantic Segmentation of Photogrammetric 3D Textured Meshes.

Architecture Overview:
  1. Stage 0 (Full-Res Faces): D3-Equivariant BTTC (15-pt T_4 lattice) + Bi-Res Dual-Topology
     Stream (2x FullResDualWindowBlock pre-voxelization, 2x post-unpooling).
  2. Face-to-Voxel Bridge: InclinationCreaseStem using Z-rotation-invariant routing to separate
     horizontal and vertical faces at voxelization with invariant alignment-modulated unpooling.
  3. 5-Scale Batch-Invariant Sparse Pyramid (v -> 2v -> 4v -> 8v -> 16v): LayerNorm
     VolumetricLNResBlocks paired with multi-order geometry-gated Bi-SSD at 4v/8v/16v and
     crop-wide SO(2)-invariant GlobalSceneGeoAttn at the 16v bottleneck.
  4. Output Head: Auxiliary volumetric supervision head + Zero-Flux Perona-Malik BGSR-v2
     shared-edge boundary refinement head.
"""

from __future__ import annotations

from typing import Dict, Tuple
import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bgsr import ZeroFluxBGSRv2Head
from .bires import FullResDualWindowBlock
from .bissd_geoattn import GlobalSceneGeoAttn, VolumetricGeoSSMBlock
from .bttc import BTTCEncoder
from .common import scatter_max, serialize_points
from .pyramid import VolumetricLNResBlock, pool_geo_by_spconv_indices
from .stem import InclinationCreaseStem


class TopoSSMFormer(nn.Module):
    """Unified TopoSSMFormer architecture (31.95M parameters)."""

    def __init__(
        self,
        num_classes: int,
        voxel_size: float = 0.25,
        geom_dim: int = 12,
        edge_dim: int = 7,
        face_dim: int = 64,
        cs: Tuple[int, int, int, int, int] = (48, 96, 160, 224, 288),
        patch_size: int = 256,
        state_dim: int = 16,
        chunk_size: int = 64,
        drop_path: float = 0.15,
    ):
        super().__init__()
        self.voxel_size = float(voxel_size)
        self.num_classes = int(num_classes)
        c0, c1, c2, c3, c4 = cs
        dp_scale = float(drop_path) / 0.15

        # 1. Stage 0: D3-Equivariant BTTC + Pre-Voxelization Bi-Res Dual-Topology Stream
        self.stem = BTTCEncoder(geom_dim=geom_dim, out_dim=face_dim, tex_dim=24)
        self.face_enc = nn.ModuleList(
            [
                FullResDualWindowBlock(
                    face_dim,
                    num_heads=4,
                    patch_size=patch_size,
                    edge_dim=edge_dim,
                    order="hilbert",
                    drop_path=0.03 * dp_scale,
                ),
                FullResDualWindowBlock(
                    face_dim,
                    num_heads=4,
                    patch_size=patch_size,
                    edge_dim=edge_dim,
                    order="z",
                    drop_path=0.05 * dp_scale,
                ),
            ]
        )

        # 2. Inclination-Disentangled Crease Stem with Z-rotation-invariant routing (face -> v)
        self.orient_stem = InclinationCreaseStem(face_dim=face_dim, vox_dim=c0)

        # 3. 5-Scale Batch-Invariant Sparse Volumetric-SSM Encoder (v -> 2v -> 4v -> 8v -> 16v)
        self.enc0 = nn.ModuleList(
            [
                VolumetricLNResBlock(c0, c0, "subm0", 0.02 * dp_scale),
                VolumetricLNResBlock(c0, c0, "subm0", 0.04 * dp_scale),
            ]
        )

        self.down1 = spconv.SparseConv3d(c0, c1, 2, stride=2, bias=False, indice_key="down1")
        self.norm_d1 = nn.LayerNorm(c1)
        self.enc1 = nn.ModuleList(
            [
                VolumetricLNResBlock(c1, c1, "subm1", 0.06 * dp_scale),
                VolumetricLNResBlock(c1, c1, "subm1", 0.08 * dp_scale),
            ]
        )

        self.down2 = spconv.SparseConv3d(c1, c2, 2, stride=2, bias=False, indice_key="down2")
        self.norm_d2 = nn.LayerNorm(c2)
        self.enc2 = nn.ModuleList(
            [
                VolumetricLNResBlock(c2, c2, "subm2", 0.09 * dp_scale),
                VolumetricLNResBlock(c2, c2, "subm2", 0.11 * dp_scale),
            ]
        )
        self.ssm_e2 = VolumetricGeoSSMBlock(
            c2,
            num_heads=4,
            order="hilbert",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path * 0.7,
        )

        self.down3 = spconv.SparseConv3d(c2, c3, 2, stride=2, bias=False, indice_key="down3")
        self.norm_d3 = nn.LayerNorm(c3)
        self.enc3 = nn.ModuleList(
            [
                VolumetricLNResBlock(c3, c3, "subm3", 0.12 * dp_scale),
                VolumetricLNResBlock(c3, c3, "subm3", 0.14 * dp_scale),
            ]
        )
        self.ssm_e3a = VolumetricGeoSSMBlock(
            c3,
            num_heads=8,
            order="hilbert-trans",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path * 0.85,
        )
        self.ssm_e3b = VolumetricGeoSSMBlock(
            c3,
            num_heads=8,
            order="z-trans",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path * 0.9,
        )

        self.down4 = spconv.SparseConv3d(c3, c4, 2, stride=2, bias=False, indice_key="down4")
        self.norm_d4 = nn.LayerNorm(c4)
        self.enc4 = nn.ModuleList(
            [
                VolumetricLNResBlock(c4, c4, "subm4", 0.15 * dp_scale),
                VolumetricLNResBlock(c4, c4, "subm4", 0.15 * dp_scale),
            ]
        )
        self.ssm_e4 = VolumetricGeoSSMBlock(
            c4,
            num_heads=8,
            order="hilbert",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path,
        )
        self.global_16v = GlobalSceneGeoAttn(c4, num_heads=8, drop_path=drop_path)

        # 4. 5-Scale Sparse Volumetric-SSM Decoder (16v -> 8v -> 4v -> 2v -> v)
        self.up4 = spconv.SparseInverseConv3d(c4, c3, 2, bias=False, indice_key="down4")
        self.norm_u4 = nn.LayerNorm(c3)
        self.dec3 = VolumetricLNResBlock(c3 * 2, c3, "subm3", 0.10 * dp_scale)
        self.ssm_d3 = VolumetricGeoSSMBlock(
            c3,
            num_heads=8,
            order="hilbert",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path * 0.6,
        )

        self.up3 = spconv.SparseInverseConv3d(c3, c2, 2, bias=False, indice_key="down3")
        self.norm_u3 = nn.LayerNorm(c2)
        self.dec2 = VolumetricLNResBlock(c2 * 2, c2, "subm2", 0.08 * dp_scale)
        self.ssm_d2 = VolumetricGeoSSMBlock(
            c2,
            num_heads=4,
            order="z",
            state_dim=state_dim,
            chunk_size=chunk_size,
            drop_path=drop_path * 0.5,
        )

        self.up2 = spconv.SparseInverseConv3d(c2, c1, 2, bias=False, indice_key="down2")
        self.norm_u2 = nn.LayerNorm(c1)
        self.dec1 = VolumetricLNResBlock(c1 * 2, c1, "subm1", 0.05 * dp_scale)

        self.up1 = spconv.SparseInverseConv3d(c1, c0, 2, bias=False, indice_key="down1")
        self.norm_u1 = nn.LayerNorm(c0)
        self.dec0 = VolumetricLNResBlock(c0 * 2, c0, "subm0", 0.03 * dp_scale)

        # 5. Post-Unpooling Full-Resolution Bi-Res Stream + Auxiliary & Zero-Flux BGSR-v2 Heads
        self.face_dec = nn.ModuleList(
            [
                FullResDualWindowBlock(
                    face_dim,
                    num_heads=4,
                    patch_size=patch_size,
                    edge_dim=edge_dim,
                    order="hilbert-trans",
                    drop_path=0.05 * dp_scale,
                ),
                FullResDualWindowBlock(
                    face_dim,
                    num_heads=4,
                    patch_size=patch_size,
                    edge_dim=edge_dim,
                    order="z-trans",
                    drop_path=0.03 * dp_scale,
                ),
            ]
        )

        self.aux_head = nn.Linear(c0, num_classes)
        self.head = ZeroFluxBGSRv2Head(face_dim, num_classes, edge_dim=edge_dim)

    @staticmethod
    def _strided_down(
        conv: spconv.SparseConv3d, norm: nn.LayerNorm, x: spconv.SparseConvTensor
    ) -> spconv.SparseConvTensor:
        with torch.amp.autocast("cuda", enabled=False):
            y = conv(x.replace_feature(x.features.float()))
            return y.replace_feature(F.gelu(norm(y.features)))

    @staticmethod
    def _inv_up(
        up_conv: spconv.SparseInverseConv3d,
        norm: nn.LayerNorm,
        x_low: spconv.SparseConvTensor,
        x_skip: spconv.SparseConvTensor,
    ) -> spconv.SparseConvTensor:
        with torch.amp.autocast("cuda", enabled=False):
            u = up_conv(x_low.replace_feature(x_low.features.float()))
            u_f = F.gelu(norm(u.features))
            return u.replace_feature(torch.cat([u_f, x_skip.features.float()], dim=-1))

    def forward(self, batch_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        coords = batch_dict["coords"]
        normals = batch_dict["normals"]
        rgb = batch_dict["rgb"]
        geom = batch_dict["geom"]
        bary15 = batch_dict["bary15"]
        edge_index = batch_dict["edge_index"]
        edge_attr = batch_dict["edge_attr"]
        batch = batch_dict["batch"]
        B = int(batch_dict["batch_size"])
        v = self.voxel_size

        # Stage 0: D3-BTTC + Pre-Voxelization Bi-Res Dual-Topology Stream
        h0 = self.stem(geom, rgb, bary15)
        gmin = scatter_max(-coords, batch, dim=0, dim_size=B)[0] * -1.0
        q_fine = torch.floor((coords - gmin[batch]) / (v * 0.5)).long().clamp(min=0)
        ord_cache = {
            o_name: serialize_points(q_fine, batch, o_name)
            for o_name in ("hilbert", "z", "hilbert-trans", "z-trans")
        }
        for blk in self.face_enc:
            s_idx, inv_idx = ord_cache[blk.order]
            h0 = blk(h0, coords, normals, edge_index, edge_attr, s_idx, inv_idx, v, batch=batch)

        # Inclination-Disentangled Voxelization with Z-rotation-invariant routing (scale v)
        vox_f, sp_idx, sp_shape, inv0, _, (c0_g, n0_g, r0_g) = (
            self.orient_stem.voxelize_and_pool(h0, coords, normals, rgb, batch, v, B)
        )
        x0 = spconv.SparseConvTensor(vox_f.float(), sp_idx, sp_shape, B)
        for blk in self.enc0:
            x0 = blk(x0)

        # Scale 1 (2v)
        x1 = self._strided_down(self.down1, self.norm_d1, x0)
        for blk in self.enc1:
            x1 = blk(x1)
        c1_g, n1_g, r1_g = pool_geo_by_spconv_indices(x1, x0.indices, c0_g, n0_g, r0_g)

        # Scale 2 (4v) + Geometry-Gated Bi-SSD
        x2 = self._strided_down(self.down2, self.norm_d2, x1)
        for blk in self.enc2:
            x2 = blk(x2)
        c2_g, n2_g, r2_g = pool_geo_by_spconv_indices(x2, x1.indices, c1_g, n1_g, r1_g)
        x2 = self.ssm_e2(x2, c2_g, n2_g, r2_g, v * 4.0)

        # Scale 3 (8v) + 2x Multi-Order Geometry-Gated Bi-SSD
        x3 = self._strided_down(self.down3, self.norm_d3, x2)
        for blk in self.enc3:
            x3 = blk(x3)
        c3_g, n3_g, r3_g = pool_geo_by_spconv_indices(x3, x2.indices, c2_g, n2_g, r2_g)
        x3 = self.ssm_e3a(x3, c3_g, n3_g, r3_g, v * 8.0)
        x3 = self.ssm_e3b(x3, c3_g, n3_g, r3_g, v * 8.0)

        # Scale 4 (16v) + Geometry-Gated Bi-SSD + Crop-Wide Geometric Self-Attention
        x4 = self._strided_down(self.down4, self.norm_d4, x3)
        for blk in self.enc4:
            x4 = blk(x4)
        c4_g, n4_g, r4_g = pool_geo_by_spconv_indices(x4, x3.indices, c3_g, n3_g, r3_g)
        x4 = self.ssm_e4(x4, c4_g, n4_g, r4_g, v * 16.0)
        x4 = self.global_16v(x4, c4_g, n4_g, v * 16.0, B)

        # Decoder Pyramid (16v -> 8v -> 4v -> 2v -> v)
        u3 = self.dec3(self._inv_up(self.up4, self.norm_u4, x4, x3))
        u3 = self.ssm_d3(u3, c3_g, n3_g, r3_g, v * 8.0)

        u2 = self.dec2(self._inv_up(self.up3, self.norm_u3, u3, x2))
        u2 = self.ssm_d2(u2, c2_g, n2_g, r2_g, v * 4.0)

        u1 = self.dec1(self._inv_up(self.up2, self.norm_u2, u2, x1))
        u0 = self.dec0(self._inv_up(self.up1, self.norm_u1, u1, x0))

        # Z-Rotation-Invariant-Cue Unpooling + Post Bi-Res + Zero-Flux BGSR-v2 Refinement
        vox_out = u0.features
        aux_logits = self.aux_head(vox_out)[inv0]
        h0_dec = self.orient_stem.unpool_to_faces(vox_out, h0, normals, n0_g, inv0)
        for blk in self.face_dec:
            s_idx, inv_idx = ord_cache[blk.order]
            h0_dec = blk(
                h0_dec, coords, normals, edge_index, edge_attr, s_idx, inv_idx, v, batch=batch
            )

        logits, edge_logits = self.head(h0_dec, edge_index, edge_attr)
        out = {"logits": logits, "aux_logits": aux_logits}
        if edge_logits is not None:
            out["edge_logits"] = edge_logits
        return out
