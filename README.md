<div align="center">

# TopoSSMFormer

### Face–Voxel Semantic Segmentation of Photogrammetric Textured Meshes for Heritage and Urban Scenes

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset License](https://img.shields.io/badge/Dataset-CC%20BY--NC--SA%204.0-orange.svg)](docs/DATA_USE_AGREEMENT.md)
[![Benchmark](https://img.shields.io/badge/MingWall3D-7.58M%20Faces%20%7C%2033%20Tiles-1B4F72.svg)](docs/DATASET_CARD.md)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Gated%20Dataset-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/TanWeiJie123/MingWall3D)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12486-007EC6.svg)](https://doi.org/10.57967/hf/12486)

</div>

Official PyTorch implementation of **TopoSSMFormer** (31.95M parameters) and the **MingWall3D** photogrammetric 3D textured mesh heritage benchmark from:

> **TopoSSMFormer: Face–voxel semantic segmentation of photogrammetric textured meshes for heritage and urban scenes**
> Tiancheng Liu, Wenlei Fan, Jiacheng Li, Qingwu Hu\*, Xujie Zhang\*
> *School of Remote Sensing and Information Engineering, Hubei Luojia Laboratory, & State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing, Wuhan University*

---

## News

- **[2026-12]** Release of the clean, modular **TopoSSMFormer** PyTorch codebase (`strict=True` verified against all three paper checkpoints).
- **[2026-12]** Released **MingWall3D v1.0** (`33` UAV photogrammetric textured mesh tiles, `7.58M` faces, `34.1 ha`, UV texture atlases up to 8K + lossless 15-pt $T_4$ & dual-graph `.npz` caches) and official pretrained checkpoints (`MingWall3D`, `SUM`, `seMet`) via **Hugging Face Gated Access** ([`TanWeiJie123/MingWall3D`](https://huggingface.co/datasets/TanWeiJie123/MingWall3D), DOI: [`10.57967/hf/12486`](https://doi.org/10.57967/hf/12486)).

---

## Motivation & Overview

Automated semantic parsing of photogrammetric 3D textured meshes underpins Scan-to-HBIM conservation documentation, structural inspection, and urban digital twins, yet irregular triangulations expose a fundamental conflict between global scene context, sub-voxel part fidelity, and boundary sharpness.

<div align="center">
  <img src="assets/fig1_motivation.png" width="98%" alt="TopoSSMFormer face-voxel segmentation teaser and MingWall3D component takeoff"/>
</div>

**TopoSSMFormer** unifies a full-resolution manifold face stream (**Bi-Res**, $D=64$) with a five-scale batch-invariant **LayerNorm** sparse volumetric pyramid ($v \to 16v$) through four mesh-native mechanisms:

1. **$D_3$-Equivariant Barycentric Triangular Texture Convolution (`D3-BTTC`)**: Two-layer isotropic + absolute-gradient lattice convolution on the 15-point order-4 barycentric UV lattice ($T_4$) with 4-orbit $D_3$-invariant pooling, eliminating triangle vertex-winding bias.
2. **Bi-Resolution Dual-Topology Stream (`Bi-Res`) + `InclinationCreaseStem` (Z-rotation-invariant routing)**: Preserves sub-voxel architectural elements (`ascent_stairs`, `parapet`, curbs, vehicles) at full face resolution while separating horizontal ($|n_z| > 0.7071$) and vertical ($|n_z| \le 0.7071$) faces at voxelization, avoiding axis-aligned orientation discontinuities across the face-voxel bridge.
3. **Scale-Hierarchical Multi-Order Geometry-Gated `Bi-SSD` + 16v `GlobalSceneGeoAttn`**: Cycles four 3D space-filling orderings (Gray-code-based Skilling serialization, `Z`-order, and their XY transposes; API keys `'hilbert'`, `'hilbert-trans'`, `'z'`, `'z-trans'`) with a 6-D geometric decay gate across $4v/8v/16v$, paired with exact all-pairs SO(2)-invariant geometric self-attention at the coarsest $16v$ bottleneck (133–788 active voxels per crop).
4. **Neumann Self-Loop Perona–Malik Boundary Refinement (`ZeroFluxBGSRv2Head`)**: Applies two-step feature diffusion and bounded logit refinement using the insulating Neumann denominator $(1 + S_i)$ on shared mesh edges, halting cross-boundary leakage on thin one-face structures.

<div align="center">
  <img src="assets/fig2_architecture.png" width="98%" alt="TopoSSMFormer overall architecture"/>
</div>

---

## Main Benchmark Results

All neural methods are trained from scratch for 150 epochs under an identical protocol across **MingWall3D** (Laiyuan Ming Great Wall, 7 classes), **SUM** (Helsinki, 6 classes), and **seMet** (Hong Kong, 4 classes), alongside the handcrafted `SUM-RF` baseline. Primary metrics reported in the paper are standard single-pass held-out area-weighted mIoU (`a-mIoU`, %) and exact shared-edge Boundary F1 (`edge-bF1`, %).

| Rank | Method | Paradigm | Params | 3-DS a-mIoU | 3-DS edge-bF1 | MingWall3D | SUM (Helsinki) | seMet (HK) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **TopoSSMFormer (Ours)** | **Face-Voxel SSM** | **31.95M** | **73.84** | **30.01** | **58.87** | **80.61** | **82.04** |
| 2 | SpConv-UNet | Sparse 3D CNN | 44.05M | 71.27 | 25.35 | 54.39 | 77.58 | 81.84 |
| 3 | OctFormer-style | Dilated Window Attn | 30.48M | 69.77 | 25.36 | 50.94 | 77.96 | 80.43 |
| 4 | LMSeg (Official) | Mesh Dual-GNN | 2.39M | 66.16 | 21.01 | 53.46 | 73.61 | 71.42 |
| 5 | PTv3 (Official) | 3D Transformer | 46.21M | 66.14 | 21.52 | 51.14 | 73.56 | 73.72 |
| 6 | GraphDiff-Net | Dual-Graph Diff. | 3.01M | 63.63 | 20.45 | 42.16 | 76.30 | 72.43 |
| 7 | SUM-RF | Random Forest | -- | 57.32 | 17.39 | 32.81 | 70.24 | 68.90 |

### Optional $Z$-Rotation Test-Time Augmentation (TTA)

Although all main paper tables report standard single-pass inference without TTA, `tools/test.py` includes optional multi-angle $Z$-rotation TTA (`--tta-rots {2,4,8}`), which averages predicted softmax probabilities over rotated mesh copies around the vertical axis (for example, `4x` over `0°, 90°, 180°, 270°`) when additional accuracy is prioritized over latency.

**4x $Z$-Rotation TTA Across Three Benchmarks (`a-mIoU`, %):**

| Method | 3-DS Macro (4x TTA) | MingWall3D | SUM (Helsinki) | seMet (HK) |
| :--- | :---: | :---: | :---: | :---: |
| **TopoSSMFormer (Ours)** | **74.57** | **60.56** | **80.63** (`48.78` bF1) | **82.51** |
| SpConv-UNet | 72.51 | 57.36 | 77.84 | 82.34 |
| OctFormer-style | 70.88 | 52.58 | 78.06 | 82.01 |
| LMSeg (Official) | 67.93 | 57.40 | 74.18 | 72.20 |
| PTv3 (Official) | 67.38 | 52.27 | 74.81 | 75.07 |
| GraphDiff-Net | 63.85 | 42.44 | 76.24 | 72.88 |

*Note: On MingWall3D under 4x TTA, TopoSSMFormer also achieves `58.48 ± 2.53%` across paired seeds `{42, 1024, 2026}` and `62.50%` at `v = 0.35 m` (`61.74%` single-pass).*

**Multi-Angle TTA & Crop Overlap Speed–Accuracy Sweep on MingWall3D (`v = 0.25 m`, 7 test tiles, NVIDIA A30, RAM-cached inference only; excluding disk I/O & export, 8.44 s end-to-end in Paper Table 12):**

| Inference Setting | MingWall3D a-mIoU (%) | edge-bF1 (%) | Runtime (s/tile) | 7-Tile Total (s) |
| :--- | :---: | :---: | :---: | :---: |
| Single-pass (`--tta-rots 1`, overlap `0.25`, default) | 58.87 | 16.78 | 1.05 | 7.38 |
| Single-pass (`--tta-rots 1`, overlap `0.50`) | 61.20 | 17.18 | **1.36** | **9.50** |
| 2x $Z$-Rotation TTA (`--tta-rots 2`, overlap `0.25`) | 59.55 | 17.37 | 1.90 | 13.29 |
| 4x $Z$-Rotation TTA (`--tta-rots 4`, overlap `0.25`) | 60.56 | 17.94 | 3.46 | 24.24 |
| 8x $Z$-Rotation TTA (`--tta-rots 8`, overlap `0.25`) | **61.44** | **18.19** | 6.67 | 46.66 |

> **Practical Tip:** Increasing crop overlap to `0.50` in a single forward pass reaches `61.20%` a-mIoU at `1.36 s/tile`, capturing nearly the full accuracy of `8x` TTA (`61.44%` at `6.67 s/tile`) at almost `5x` higher speed.

### Highlights Across Extended Engineering Benchmarks

- **Paired 3-Seed Stability (MingWall3D, Seeds `42 / 1024 / 2026`)**: **57.72 ± 2.15%** (`58.48 ± 2.53%` with optional 4x TTA) vs. `51.79 ± 1.01%` (PTv3 Official) and `48.94 ± 3.86%` (SpConv-UNet) — winning `3/3` seeds.
- **Mixed-Label Sub-Voxel Fidelity**: `+8.72 / +12.81 / +3.22 pp` over SpConv-UNet and `+9.19 / +16.68 / +6.76 pp` over PTv3 Official inside mixed-class base voxels across MingWall3D / SUM / seMet.
- **Scan-to-HBIM Topological Coherence & Quantity Takeoff**: `#1` foreground fragmentation ratio (`Frag_fg`) across all 3 benchmarks (`6.70x` / `1.98x` / `1.87x`, reducing spurious islands by **27–71%** relative to neural baselines), `25.09%` heritage BoQ MAPE (vs. `41.06–44.18%` for PTv3 and SpConv-UNet), and `#1` seMet MAPE (`1.27%`).
- **Cross-Continent Zero-Shot Transfer (`SUM -> seMet`)**: **74.03%** a-mIoU without target fine-tuning (surpassing supervised GraphDiff-Net, LMSeg, and PTv3 trained directly on seMet).
- **Single-GPU Efficiency (NVIDIA A30, BF16)**: `145.9–165.1k faces/s` full-tile end-to-end throughput (`1.09–1.58 GiB` peak VRAM on 49k–65k crops; `4.19 GiB` at 196k isolated crops).

<div align="center">
  <img src="assets/fig4_qualitative_mingwall3d.png" width="98%" alt="Qualitative 3D segmentation comparison on MingWall3D"/>
</div>

---

## Repository Structure

```text
TopoSSMFormer/
├── assets/                          # Paper teaser, architecture, dataset & qualitative figures
├── configs/
│   ├── mingwall3d.yaml              # MingWall3D (7 classes, v=0.25m, 49,152 faces/crop)
│   ├── gw_meshseg7.yaml             # Legacy compatibility alias for MingWall3D
│   ├── sum_helsinki.yaml            # SUM Helsinki (6 classes, v=0.50m, 65,536 faces/crop)
│   └── semet_hongkong.yaml          # seMet Hong Kong (4 classes, v=0.40m, 65,536 faces/crop)
├── docs/
│   ├── DATASET_CARD.md              # Detailed MingWall3D schema, split audit & taxonomy
│   └── DATA_USE_AGREEMENT.md        # Bilingual Chinese-English academic Data Use Agreement
├── sample_data/
│   ├── Tile_S04_+010_mini.npz       # Bundled 16,384-face Great Wall crop for instant verification
│   └── README.md
├── topossmformer/
│   ├── models/
│   │   ├── common.py                # GPU 3D Gray-code/Z serialization, scatter ops, DropPath, SwiGLU
│   │   ├── bttc.py                  # D3-Equivariant Barycentric Triangular Texture Conv (D3-BTTC)
│   │   ├── bires.py                 # FullResDualWindowBlock (Dual-Edge + Serialized Window Attn)
│   │   ├── stem.py                  # InclinationCreaseStem (Z-rotation-invariant routing & alignment cues)
│   │   ├── pyramid.py               # Batch-invariant VolumetricLNResBlock & multi-scale geo pooling
│   │   ├── bissd_geoattn.py         # DihedralGatedBiSSD (chunked SSD) + 16v GlobalSceneGeoAttn
│   │   ├── bgsr.py                  # ZeroFluxBGSRv2Head (Perona-Malik Neumann 1+S diffusion)
│   │   └── topossmformer.py         # Unified 31.95M-parameter TopoSSMFormer
│   ├── losses/unified_loss.py       # Area-modulated CE + Soft Dice + Aux CE + Shared-Edge BCE
│   ├── datasets/mesh_dataset.py     # RAM-cached loader, Morton tiling & induced subgraph extraction
│   └── utils/                       # YAML config loader, mIoU/edge-bF1/HBIM evaluation suite
├── tools/
│   ├── verify_install.py            # Zero-download smoke test on bundled sample_data/
│   ├── prepare_mesh_cache.py        # Lossless PLY + UV atlases (up to 8K) -> 15-pt T4 + dual-graph .npz
│   ├── train.py                     # Unified 150-epoch training script
│   ├── test.py                      # Full-tile 1x & 4x TTA evaluation + Scan-to-HBIM metrics
│   ├── infer.py                     # Standalone inference (.npz or .ply -> .npy, BoQ .json, colored .ply)
│   └── benchmark_efficiency.py      # Single-GPU latency, throughput & peak VRAM profiler
├── LICENSE                          # MIT License (code)
└── requirements.txt
```

---

## Getting Started

### 1. Environment Installation

TopoSSMFormer requires Python `>= 3.10`, PyTorch `>= 2.1` with CUDA, and `spconv` matching your CUDA version (pure-PyTorch scatter fallbacks are built in, so `torch-scatter` is optional):

```bash
conda create -n topossmformer python=3.11 -y
conda activate topossmformer

# Install PyTorch (adjust cu121 to match your CUDA toolkit)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install spconv matching your CUDA toolkit (e.g. spconv-cu118 or spconv-cu121)
pip install spconv-cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### 2. Zero-Download Installation Verification

Run the built-in smoke test on the bundled `16,384`-face Great Wall sample crop (`sample_data/Tile_S04_+010_mini.npz`):

```bash
python tools/verify_install.py
```

If you have downloaded the pretrained MingWall3D checkpoint (`topossmformer_mingwall3d.pt`), verify `strict=True` weight loading directly:

```bash
python tools/verify_install.py --checkpoint weights/topossmformer_mingwall3d.pt
```

### 3. Training from Scratch

```bash
# MingWall3D (Laiyuan Ming Great Wall, 7 classes; pass --voxel-size 0.35 or --tile-list for sensitivity/scarcity runs)
python tools/train.py \
    --config configs/mingwall3d.yaml \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --output-dir runs/topossmformer_mingwall3d

# SUM (Helsinki, 6 classes)
python tools/train.py \
    --config configs/sum_helsinki.yaml \
    --data-dir data/SUM_rich_cache \
    --output-dir runs/topossmformer_sum

# seMet (Hong Kong, 4 classes)
python tools/train.py \
    --config configs/semet_hongkong.yaml \
    --data-dir data/seMet_rich_cache \
    --output-dir runs/topossmformer_semet
```

### 4. Evaluation (1x / 4x TTA + Scan-to-HBIM Metrics)

```bash
# Single-pass (1x) + Scan-to-HBIM 1/2/3-ring bF1, Frag_fg, FG total bias & BoQ MAPE
python tools/test.py \
    --config configs/mingwall3d.yaml \
    --checkpoint weights/topossmformer_mingwall3d.pt \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --split test --tta-rots 1 --hbim

# Optional 4x (or 8x) Z-rotation Test-Time Augmentation
python tools/test.py \
    --config configs/mingwall3d.yaml \
    --checkpoint weights/topossmformer_mingwall3d.pt \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --split test --tta-rots 4
```

*Notes: (1) Under BF16 mixed precision, run-to-run floating-point rounding can cause minor `±0.01 pp` variations on boundary F1 across hardware/CUDA builds. (2) `DATASET_META["mingwall3d"]["palette"]` stores the semantic RGB encoding used during UV annotation and PLY export, whereas paper qualitative figures use a separate colorblind-friendly display palette.*

### 5. Standalone Inference & Custom Textured PLY Preprocessing

Run inference directly on a `.npz` tile or a raw UV-textured `.ply` mesh (exports face labels `.npy`, HBIM surface-area BoQ `.json`, and an optional semantic-colored `.ply`):

```bash
python tools/infer.py \
    --config configs/mingwall3d.yaml \
    --checkpoint weights/topossmformer_mingwall3d.pt \
    --input data/MingWall3D_v1.0/cache_rich/test/Tile_S04_+010.npz \
    --source-ply data/MingWall3D_v1.0/meshes/test/Tile_S04_+010.ply \
    --output-dir outputs/Tile_S04_+010
```

To rebuild rich `.npz` caches from raw textured `.ply` + `.jpg` splits (for MingWall3D, [SUM](https://3d.bk.tudelft.nl/projects/meshannotation/), or [seMet](https://github.com/ziwei-3d/UrbanSegNet)):

```bash
# Write to a separate output directory to avoid overwriting the precomputed release cache_rich
python tools/prepare_mesh_cache.py \
    --mesh-dir data/MingWall3D_v1.0/meshes \
    --out-dir data/MingWall3D_v1.0/cache_rich_rebuilt \
    --preset mingwall3d --workers 4
```

---

## MingWall3D Dataset & Pretrained Weights (Hugging Face Gated Access)

<div align="center">
  <img src="assets/fig3_mingwall3d_dataset.png" width="98%" alt="MingWall3D benchmark overview"/>
</div>

To protect sensitive cultural heritage locations while supporting reproducible academic research, the complete **MingWall3D v1.0** benchmark (33 binary `.ply` meshes with all 151 paired UV `.jpg` texture atlases up to 8K + precomputed lossless `.npz` caches + metadata + integrity verifier) and all three official pretrained **TopoSSMFormer** checkpoints (`MingWall3D`, `SUM`, `seMet`) are hosted on **Hugging Face Hub under Gated Access (Manual Approval)** (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement):

> **Access Approval Policy / 数据集审批说明:** **Dataset access requests will be reviewed and approved only after the formal publication of the associated paper; requests submitted prior to publication will not be approved.**（**本数据集将在论文正式发表后开放审批获取；论文发表前提交的访问申请均不予审批通过**。）

- **Hugging Face Dataset Portal:** <https://huggingface.co/datasets/TanWeiJie123/MingWall3D> *(submit the bilingual access request form on Hugging Face; requests will be approved after paper publication)*
- **Permanent Dataset DOI:** [`https://doi.org/10.57967/hf/12486`](https://doi.org/10.57967/hf/12486)
- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement (中英双语数据使用协议):** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

### Archive Contents (2.38 GB / 2.22 GiB Total)

| Archive File | Size | Contents | Intended Use |
| :--- | :---: | :--- | :--- |
| `MingWall3D_v1.0_docs_and_metadata.zip` | `4.61 MB` | `README.md`, `DATASET_CARD.md`, `DATA_USE_AGREEMENT.md`, `LICENSE`, `verify_dataset.py`, `metadata/*`, `previews/*` | Documentation, splits, & SHA-256 verification |
| `MingWall3D_v1.0_meshes_ply_uv.zip` | `908.52 MB` | `meshes/{train,validate,test}/*.ply` + all `151` paired UV `.jpg` atlases (up to 8K) | Full 3D visualization (MeshLab/CloudCompare) & raw preprocessing |
| `MingWall3D_v1.0_cache_train.zip` | `700.05 MB` | `cache_rich/train/*.npz` (`19` training tiles) | Direct fast PyTorch training |
| `MingWall3D_v1.0_cache_val_test.zip` | `413.94 MB` | `cache_rich/{validate,test}/*.npz` (`7` val + `7` test tiles) | Direct validation & held-out test evaluation |
| `TopoSSMFormer_Pretrained_Weights.zip` | `356.48 MB` | `topossmformer_mingwall3d.pt` (`58.87%` / `60.56%` TTA), `topossmformer_sum.pt` (`80.61%`), `topossmformer_semet.pt` (`82.04%`) | Reproducing all paper tables & running inference |
| `SHA256SUMS.txt` | `0.5 KB` | SHA-256 checksums for all five release archives | Download integrity verification |

After your access request is approved, download, verify, and extract the archives via:

```bash
pip install -U huggingface_hub
hf auth login
hf download TanWeiJie123/MingWall3D --repo-type dataset --local-dir ./MingWall3D_v1.0_archives

cd MingWall3D_v1.0_archives
sha256sum -c SHA256SUMS.txt
mkdir -p ../data ../weights
for z in MingWall3D_v1.0_*.zip; do unzip -q "$z" -d ../data; done
unzip -qj TopoSSMFormer_Pretrained_Weights.zip -d ../weights
python ../data/MingWall3D_v1.0/verify_dataset.py
```

Please review the structured [Dataset Card](docs/DATASET_CARD.md) and bilingual [Data Use Agreement](docs/DATA_USE_AGREEMENT.md) before using MingWall3D.

---

## Citation

If you find **TopoSSMFormer** or **MingWall3D** useful in your research, please cite both the dataset record and the paper:

```bibtex
@misc{tiancheng_liu_2026,
  author       = {Tiancheng Liu},
  title        = {MingWall3D (Revision 94d4234)},
  year         = {2026},
  url          = {https://huggingface.co/datasets/TanWeiJie123/MingWall3D},
  doi          = {10.57967/hf/12486},
  publisher    = {Hugging Face}
}

@article{liu2026topossmformer,
  title   = {TopoSSMFormer: Face-voxel semantic segmentation of photogrammetric textured meshes for heritage and urban scenes},
  author  = {Liu, Tiancheng and Fan, Wenlei and Li, Jiacheng and Hu, Qingwu and Zhang, Xujie},
  journal = {Automation in Construction},
  year    = {2026},
  note    = {Under review}
}
```

---

## License & Acknowledgments

- **Code**: Released under the [MIT License](LICENSE).
- **MingWall3D Dataset**: Released under `CC BY-NC-SA 4.0` for **non-commercial academic research and cultural heritage conservation** via Hugging Face Gated Access (<https://huggingface.co/datasets/TanWeiJie123/MingWall3D>, DOI: [`10.57967/hf/12486`](https://doi.org/10.57967/hf/12486); see [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)).
- **Public Benchmarks**: We gratefully acknowledge the creators of [SUM (Helsinki)](https://3d.bk.tudelft.nl/projects/meshannotation/) and [seMet (Hong Kong)](https://github.com/ziwei-3d/UrbanSegNet), as well as the open-source communities behind `spconv`, `Pointcept` (PTv3), and `LMSeg`.
- **Funding**: Supported by the National Key R&D Program of China (`2024YFB3908900`) and the Hubei Provincial Natural Science Foundation of China (`No. 2025AFB434`).
