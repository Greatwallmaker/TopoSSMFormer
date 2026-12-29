<div align="center">

# TopoSSMFormer

### Face-Voxel Semantic Segmentation of Photogrammetric 3D Textured Meshes for Heritage and Urban Mapping

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code License](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Dataset License](https://img.shields.io/badge/Dataset-CC%20BY--NC--SA%204.0-orange.svg)](docs/DATA_USE_AGREEMENT.md)
[![Benchmark](https://img.shields.io/badge/MingWall3D-7.58M%20Faces%20%7C%2033%20Tiles-1B4F72.svg)](docs/DATASET_CARD.md)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-MingWall3D-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/TanWeiJie123/MingWall3D)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12486-007EC6.svg)](https://doi.org/10.57967/hf/12486)

</div>

Official PyTorch implementation of **TopoSSMFormer** (31.95M parameters) and the **MingWall3D** oblique UAV photogrammetric 3D textured mesh benchmark from:

> **TopoSSMFormer: Face-voxel semantic segmentation of photogrammetric 3D textured meshes for heritage and urban mapping**
> Tiancheng Liu, Wenlei Fan, Jiacheng Li, Qingwu Hu\*, Xujie Zhang\*
> *School of Remote Sensing and Information Engineering, Hubei Luojia Laboratory, School of Artificial Intelligence, & State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing, Wuhan University*

---

## News

- **[2026-12]** Released the modular **TopoSSMFormer** PyTorch codebase (`strict=True` verified across all three pretrained checkpoints for `MingWall3D`, `SUM`, and `seMet`).
- **[2026-12]** Released **MingWall3D v1.0** (`33` oblique UAV photogrammetric textured mesh tiles, `7.58M` faces, `34.1 ha` valid 3D surface area, `151` UV texture atlases up to 8K, and precomputed 15-pt $T_4$ + dual-graph `.npz` caches) together with official pretrained checkpoints on Hugging Face ([`TanWeiJie123/MingWall3D`](https://huggingface.co/datasets/TanWeiJie123/MingWall3D), DOI: [`10.57967/hf/12486`](https://doi.org/10.57967/hf/12486)).

---

## Motivation & Overview

Direct triangle-level semantic segmentation of photogrammetric 3D textured meshes supports accurate 3D geospatial surface mapping across steep mountain fortifications and dense urban canyons, where 2D planimetric orthophotos systematically omit **42.0--60.1%** of true 3D surface area overall and **63.7%** of steep heritage masonry. Existing sparse volumetric networks blur narrow structures inside coarse mixed voxels, whereas purely local mesh operators struggle to aggregate kilometer-scale context across irregular triangulations.

<div align="center">
  <img src="assets/fig1_overview.png" width="98%" alt="TopoSSMFormer face-voxel semantic segmentation overview on MingWall3D"/>
</div>

**TopoSSMFormer** couples a full-resolution manifold face stream (**Bi-Res**, $D=64$) with a five-scale batch-invariant **LayerNorm** sparse volumetric pyramid ($v \to 16v$) through four mesh-native mechanisms:

1. **$D_3$-Equivariant Barycentric Triangular Texture Convolution (`D3-BTTC`)**: Extracts vertex-permutation-invariant subtriangle UV texture features on the 15-point order-4 barycentric lattice ($T_4$) with 4-orbit $D_3$-invariant pooling.
2. **Bi-Resolution Dual-Topology Stream (`Bi-Res`) + $\mathrm{SO}(2)$ Inclination-Grouped Voxel Bridging (`InclinationCreaseStem`)**: Preserves narrow subvoxel structures (`ascent_stairs`, `parapet`, curbs, vehicles) at full face resolution while separating horizontal ($|n_z| > 1/\sqrt{2}$) and vertical ($|n_z| \le 1/\sqrt{2}$) faces inside coarse base voxels.
3. **Geometry-Gated Bidirectional State Space Duality (`Bi-SSD`) + Coarsest-Scale Global Geometric Self-Attention (`GlobalSceneGeoAttn`)**: Alternates four 3D space-filling orderings with 5D geometric transition cues (plus batch-boundary reset) across $4v/8v/16v$ to suppress state leakage across spatial voids and orientation folds, paired with all-pairs $\mathrm{SO}(2)$-invariant geometric self-attention at $16v$.
4. **Zero-Flux Neumann Boundary-Gated Shared-Edge Refinement (`BGSR`)**: Performs two-step feature diffusion and bounded logit smoothing with the insulating Neumann denominator $(1 + S_i)$ across shared mesh edges, sharpening semantic boundaries without over-smoothing thin components.

<div align="center">
  <img src="assets/fig3_architecture.png" width="98%" alt="TopoSSMFormer overall three-stage architecture"/>
</div>

---

## Main Benchmark Results

All 11 neural architectures are trained from scratch for 150 epochs under an identical unified protocol across **MingWall3D** (7 classes), **Helsinki SUM** (6 classes), and **Hong Kong seMet** (4 classes), evaluated alongside the handcrafted `SUM-RF` baseline. Metrics report standard single-pass held-out area-weighted mIoU (`a-mIoU`, %) and exact shared-edge Boundary F1 (`edge-bF1`, %).

| Rank | Method | Paradigm | Params | 3-DS a-mIoU | 3-DS edge-bF1 | MingWall3D | SUM (Helsinki) | seMet (HK) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **TopoSSMFormer (Ours)** | **Face-Voxel SSM** | **31.95M** | **73.84** | **30.01** | **58.87** | **80.61** | **82.04** |
| 2 | SpConv-UNet | Sparse 3D CNN | 44.05M | 71.27 | 25.35 | 54.39 | 77.58 | 81.84 |
| 3 | PointNet++ | Point-Cloud Hierarchy | 0.97M | 70.63 | 20.88 | 57.87 | 74.60 | 79.41 |
| 4 | OctFormer-style | Dilated Octree Attn | 30.48M | 69.78 | 25.36 | 50.94 | 77.96 | 80.43 |
| 5 | RandLA-Net | Point-Cloud Local Agg. | 5.00M | 68.09 | 22.10 | 49.69 | 75.22 | 79.35 |
| 6 | LMSeg | Mesh Dual-GNN | 2.39M | 66.16 | 21.01 | 53.46 | 73.61 | 71.42 |
| 7 | PTv3 | Serialized 3D Transformer | 46.21M | 66.14 | 21.52 | 51.14 | 73.56 | 73.72 |
| 8 | GraphDiff-Net | Dual-Graph Diffusion | 3.01M | 63.63 | 20.45 | 42.16 | 76.30 | 72.43 |
| 9 | PointMamba | Serialized 3D SSM | 6.60M | 62.21 | 19.95 | 41.83 | 72.20 | 72.61 |
| 10 | KPConv | Kernel-Point Conv | 18.35M | 61.57 | 17.54 | 35.93 | 72.97 | 75.80 |
| 11 | SUM-RF | Handcrafted RF | -- | 57.32 | 17.39 | 32.81 | 70.24 | 68.90 |
| 12 | DGCNN | Dynamic Graph CNN | 1.51M | 47.67 | 10.15 | 23.23 | 64.22 | 55.56 |

### Geospatial Mapping & Generalization Highlights

- **2D-vs-3D Surface Area Accounting**: While 2D orthophoto projection omits **63.7%** of MingWall3D heritage masonry area and **60.1--70.0%** of urban building area, TopoSSMFormer limits combined heritage 3D surface area bias to **-3.83%** and keeps urban building and high-vegetation area errors within **2.1%** on SUM and **0.5%** on seMet.
- **Mixed Base Voxel Fidelity**: Ranks `#1` across all 11 neural models inside mixed-class base voxels on every benchmark (**33.67%** on MingWall3D, **61.85%** on SUM, **38.30%** on seMet; **44.61%** mean), outperforming SpConv-UNet by `+3.22` to `+12.81 pp`.
- **Foreground Patch Continuity**: Achieves the lowest foreground topological fragmentation ratio (`Frag_fg`) across all three benchmarks (`6.70x` / `1.98x` / `1.87x`), reducing disconnected foreground patches by **27--96%** relative to competing neural models.
- **Spatial Validation & Out-of-Region Transfer**: Retains **52.06%** a-mIoU under `30 m` spatial autocorrelation buffer exclusion on MingWall3D, maintains **59.23 ± 0.85%** a-mIoU across 12 UAV yaw headings (`0°--330°`), and reaches **74.03%** zero-shot `SUM -> seMet` cross-city a-mIoU.
- **Single-GPU Deployment Efficiency (NVIDIA A30, BF16)**: Completes all three test splits in **56.85 s** (`155.5k faces/s` mean end-to-end throughput) within **1.09--1.58 GiB** peak VRAM.

<div align="center">
  <img src="assets/fig5_qualitative_mingwall3d.png" width="98%" alt="Qualitative 3D semantic segmentation on MingWall3D"/>
</div>

<br/>

<div align="center">
  <img src="assets/fig6_qualitative_urban.png" width="98%" alt="Qualitative 3D semantic segmentation on Helsinki SUM and Hong Kong seMet"/>
</div>

---

## Repository Structure

```text
TopoSSMFormer/
├── assets/                          # Paper overview, dataset, architecture & qualitative figures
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
│   │   ├── common.py                # GPU 3D serialization, scatter ops, DropPath, SwiGLU
│   │   ├── bttc.py                  # D3-Equivariant Barycentric Triangular Texture Conv (D3-BTTC)
│   │   ├── bires.py                 # FullResDualWindowBlock (Dual-Edge + Serialized Window Attn)
│   │   ├── stem.py                  # InclinationCreaseStem (SO(2) inclination-grouped bridging)
│   │   ├── pyramid.py               # Batch-invariant VolumetricLNResBlock & multi-scale geo pooling
│   │   ├── bissd_geoattn.py         # DihedralGatedBiSSD (chunked SSD) + 16v GlobalSceneGeoAttn
│   │   ├── bgsr.py                  # ZeroFluxBGSRHead (Perona-Malik Neumann 1+S diffusion)
│   │   └── topossmformer.py         # Unified 31.95M-parameter TopoSSMFormer
│   ├── losses/unified_loss.py       # Area-modulated CE + Soft Dice + Aux CE + Shared-Edge BCE
│   ├── datasets/mesh_dataset.py     # RAM-cached loader, Morton tiling & induced subgraph extraction
│   └── utils/                       # YAML config loader, mIoU/edge-bF1/geospatial diagnostics
├── tools/
│   ├── verify_install.py            # Zero-download smoke test on bundled sample_data/
│   ├── prepare_mesh_cache.py        # Lossless PLY + UV atlases (up to 8K) -> 15-pt T4 + dual-graph .npz
│   ├── train.py                     # Unified 150-epoch training script
│   ├── test.py                      # Full-tile evaluation + 3D continuity & area diagnostics
│   ├── infer.py                     # Standalone inference (.npz or .ply -> .npy, area .json, colored .ply)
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

# Install spconv matching your CUDA toolkit (e.g., spconv-cu118 or spconv-cu121)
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
# MingWall3D (Laiyuan Ming Great Wall, 7 classes; pass --voxel-size 0.35 or --tile-list for sensitivity/scaling runs)
python tools/train.py \
    --config configs/mingwall3d.yaml \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --output-dir runs/topossmformer_mingwall3d

# Helsinki SUM (6 classes)
python tools/train.py \
    --config configs/sum_helsinki.yaml \
    --data-dir data/SUM_rich_cache \
    --output-dir runs/topossmformer_sum

# Hong Kong seMet (4 classes)
python tools/train.py \
    --config configs/semet_hongkong.yaml \
    --data-dir data/seMet_rich_cache \
    --output-dir runs/topossmformer_semet
```

### 4. Evaluation & 3D Geospatial Diagnostics

```bash
# Single-pass evaluation (paper protocol) + 3D continuity (Frag_fg) & surface-area diagnostics
python tools/test.py \
    --config configs/mingwall3d.yaml \
    --checkpoint weights/topossmformer_mingwall3d.pt \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --split test --tta-rots 1 --geospatial

# Optional multi-angle Z-rotation test-time augmentation (--tta-rots 4 or 8)
python tools/test.py \
    --config configs/mingwall3d.yaml \
    --checkpoint weights/topossmformer_mingwall3d.pt \
    --data-dir data/MingWall3D_v1.0/cache_rich \
    --split test --tta-rots 4
```

*Notes: (1) All paper tables report standard single-pass inference (`--tta-rots 1`, overlap `0.25`) without TTA. (2) Under BF16 mixed precision, floating-point rounding can cause minor `±0.01 pp` variations on boundary F1 across hardware/CUDA builds.*

### 5. Standalone Inference & Custom Textured PLY Preprocessing

Run inference directly on a `.npz` tile or a raw UV-textured `.ply` mesh (exports face labels `.npy`, per-class 3D surface-area inventory `.json`, and an optional semantic-colored `.ply`):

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
# Write to a separate output directory to avoid overwriting precomputed cache_rich
python tools/prepare_mesh_cache.py \
    --mesh-dir data/MingWall3D_v1.0/meshes \
    --out-dir data/MingWall3D_v1.0/cache_rich_rebuilt \
    --preset mingwall3d --workers 4
```

---

## MingWall3D Dataset & Pretrained Weights

<div align="center">
  <img src="assets/fig2_mingwall3d_studyarea.png" width="98%" alt="MingWall3D study area and benchmark overview"/>
</div>

The complete **MingWall3D v1.0** benchmark (33 binary `.ply` meshes with all 151 paired UV `.jpg` texture atlases up to 8K + precomputed lossless `.npz` caches + metadata + integrity verifier) and all three official pretrained **TopoSSMFormer** checkpoints (`MingWall3D`, `SUM`, `seMet`) are hosted on **Hugging Face Hub** (`CC BY-NC-SA 4.0` + Bilingual Data Use Agreement):

- **Hugging Face Dataset Portal:** <https://huggingface.co/datasets/TanWeiJie123/MingWall3D>
- **Permanent Dataset DOI:** [`https://doi.org/10.57967/hf/12486`](https://doi.org/10.57967/hf/12486)
- **Dataset Specification:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Bilingual Data Use Agreement:** [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)

### Archive Contents (2.38 GB / 2.22 GiB Total)

| Archive File | Size | Contents | Intended Use |
| :--- | :---: | :--- | :--- |
| `MingWall3D_v1.0_docs_and_metadata.zip` | `4.61 MB` | `README.md`, `DATASET_CARD.md`, `DATA_USE_AGREEMENT.md`, `LICENSE`, `verify_dataset.py`, `metadata/*`, `previews/*` | Documentation, splits, & SHA-256 verification |
| `MingWall3D_v1.0_meshes_ply_uv.zip` | `908.52 MB` | `meshes/{train,validate,test}/*.ply` + all `151` paired UV `.jpg` atlases (up to 8K) | 3D visualization (MeshLab/CloudCompare) & raw preprocessing |
| `MingWall3D_v1.0_cache_train.zip` | `700.05 MB` | `cache_rich/train/*.npz` (`19` training tiles) | Direct fast PyTorch training |
| `MingWall3D_v1.0_cache_val_test.zip` | `413.94 MB` | `cache_rich/{validate,test}/*.npz` (`7` val + `7` test tiles) | Direct validation & held-out test evaluation |
| `TopoSSMFormer_Pretrained_Weights.zip` | `356.48 MB` | `topossmformer_mingwall3d.pt` (`58.87%`), `topossmformer_sum.pt` (`80.61%`), `topossmformer_semet.pt` (`82.04%`) | Reproducing paper tables & running inference |
| `SHA256SUMS.txt` | `0.5 KB` | SHA-256 checksums for all five release archives | Download integrity verification |

Download, verify, and extract the archives via:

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
@misc{liu2026mingwall3d,
  author       = {Liu, Tiancheng and Fan, Wenlei and Li, Jiacheng and Hu, Qingwu and Zhang, Xujie},
  title        = {{MingWall3D}: Oblique {UAV} Photogrammetric {3D} Textured Mesh Benchmark of the {Ming Great Wall}},
  year         = {2026},
  url          = {https://huggingface.co/datasets/TanWeiJie123/MingWall3D},
  doi          = {10.57967/hf/12486},
  publisher    = {Hugging Face}
}

@article{liu2026topossmformer,
  title   = {TopoSSMFormer: Face-voxel semantic segmentation of photogrammetric 3D textured meshes for heritage and urban mapping},
  author  = {Liu, Tiancheng and Fan, Wenlei and Li, Jiacheng and Hu, Qingwu and Zhang, Xujie},
  journal = {GIScience \& Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
```

---

## License & Acknowledgements

- **Code**: Released under the [MIT License](LICENSE).
- **MingWall3D Dataset**: Released under `CC BY-NC-SA 4.0` for **non-commercial academic research and cultural heritage conservation** via Hugging Face (<https://huggingface.co/datasets/TanWeiJie123/MingWall3D>, DOI: [`10.57967/hf/12486`](https://doi.org/10.57967/hf/12486); see [docs/DATA_USE_AGREEMENT.md](docs/DATA_USE_AGREEMENT.md)).
- **Public Benchmarks**: We gratefully acknowledge the creators of [SUM (Helsinki)](https://3d.bk.tudelft.nl/projects/meshannotation/) and [seMet (Hong Kong)](https://github.com/ziwei-3d/UrbanSegNet), as well as the open-source communities behind `spconv`, `Pointcept` (PTv3), and `LMSeg`.
- **Funding**: Supported by the National Key R&D Program of China (`2024YFB3908900`) and the Hubei Provincial Natural Science Foundation of China (`No. 2025AFB434`).
