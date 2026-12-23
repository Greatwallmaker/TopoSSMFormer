# MingWall3D Dataset Card (v1.0)

**MingWall3D** is a multi-class, component-level photogrammetric 3D textured mesh benchmark dedicated to large-scale linear masonry cultural heritage and direct face-level Scan-to-HBIM surface-area quantification (bill of quantities, $\text{m}^2$).

- **Official Code Repository:** <https://github.com/Greatwallmaker/TopoSSMFormer>
- **Dataset Hosting (Hugging Face Gated Access, Manual Approval):** <https://huggingface.co/datasets/TanWeiJie123/MingWall3D>
- **Permanent Dataset DOI:** <https://doi.org/10.57967/hf/12486>

---

## 1. Study Area & Photogrammetric Survey Specifications

| Property | Specification |
| :--- | :--- |
| **Geographic Region** | Ming Dynasty Great Wall heritage corridors, Laiyuan County, Hebei Province, China (four distinct corridors: Zones `S01`–`S04`) |
| **Acquisition & Native GSD** | Terrain-following oblique UAV photogrammetric surveys (`2–3 cm` native GSD), reconstructed into multi-atlas UV-textured 3D triangular meshes (up to 8K) |
| **Corridor Framing** | `30.0 m` Euclidean buffer around the heritage corridor per tile (retaining `38.0%` of raw faces and `24.8%` of raw 3D area to focus annotation on structural masonry) |
| **Total Benchmark Scale** | **33 tiles** (`19` train / `7` validate / `7` test), **7,578,754** triangular faces, **22,654,746** directed dual edges, **340,848.6 m²** (`34.1 ha`) valid 3D surface area (`340,867.6 m²` total incl. ignore) |
| **Multi-Representation Packaging** | SUM-standard binary `.ply` meshes with paired UV texture `.jpg` atlases (`151` atlases total, up to 8K) + lossless `.npz` caches (`12-D` face geometry, `15-pt` $T_4$ barycentric UV RGB, `7-D` shared-edge dual graph) |
| **Evaluation Base Grid & Crop** | Unified `0.25 m` base voxel resolution, `49,152`-face overlapping Morton crops (`25%` overlap, `100%` face coverage) |

---

## 2. Conservation Masonry Taxonomy & Split Statistics

MingWall3D spans seven conservation-oriented structural and material classes exhibiting $>1,300\times$ foreground surface-area imbalance (`background` `90.42%` vs. `ascent_stairs` `0.07%` on the held-out test split):

| Class ID | Class Name | Chinese Label | RGB Palette | Train Area (%) | Val Area (%) | Test Area (%) | Train / Val / Test Tile Coverage |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `background` | 背景 | `(180, 180, 180)` | `91.56` | `89.64` | `90.42` | `19/19` · `7/7` · `7/7` |
| `1` | `watchtower` | 敌台 | `(0, 102, 204)` | `1.91` | `2.20` | `2.10` | `9/19` · `4/7` · `4/7` |
| `2` | `rampart_walkway` | 马道 | `(230, 180, 34)` | `2.66` | `3.08` | `2.70` | `19/19` · `7/7` · `7/7` |
| `3` | `ascent_stairs` | 登城台阶 | `(127, 127, 127)` | `0.06` | `0.06` | `0.07` | `10/19` · `3/7` · `5/7` |
| `4` | `brick_wall` | 砖墙 | `(46, 158, 91)` | `2.34` | `3.29` | `2.47` | `16/19` · `7/7` · `6/7` |
| `5` | `stone_wall` | 石墙 | `(204, 68, 51)` | `1.11` | `1.40` | `1.75` | `13/19` · `4/7` · `6/7` |
| `6` | `parapet` | 垛墙 | `(186, 66, 172)` | `0.36` | `0.32` | `0.49` | `6/19` · `2/7` · `2/7` |
| `-1` | `ignore` | 忽略（隐蔽洞口） | -- | Excluded | Excluded | Excluded | Obscured hidden-door faces |

---

## 3. Quality Assurance & Zone-Stratified Split Integrity

1. **Calibrated Face-Level Attribution**: Expert UV-map annotations (up to 8K resolution) are transferred to triangular faces via 7-point barycentric UV majority voting with a strict `#7F7F7F` gray guard, unifying intact and weathered walkway surfaces into `rampart_walkway` and mapping rare obscured openings (`hidden_door`) to ignore index `-1`.
2. **Topology Hygiene**: Unanimous `3/3` shared-edge neighbor speckle cleaning refines `4,767` isolated face speckles without altering structural contours; one empty background-only tile (`Tile_S01_+015`) is excluded.
3. **Zone-Stratified Held-Out Splits**: All four heritage zones (`S01`–`S04`) are represented across `train` (`19` tiles), `validate` (`7` tiles), and `test` (`7` tiles), with **zero shared triangles between the training split and either the validation or test splits**.
   - *Transparent Seam Audit*: A narrow `55 m` seam between adjacent Zone `S04` validation tile `Tile_S04_+020` and test tile `Tile_S04_+021` contains `1,517` geometrically coincident triangles (`56.22 m²`, `0.086%` of test valid area); excluding these seam faces shifts TopoSSMFormer's test a-mIoU by only `-0.01 pp` (`58.87%` -> `58.86%`) and leaves all model rankings unchanged.

---

## 4. Directory Layout & File Schema

```text
MingWall3D_v1.0/
├── README.md                          # Quick overview, schema, and verification guide
├── DATASET_CARD.md                    # This structured dataset card
├── DATA_USE_AGREEMENT.md              # Chinese-English bilingual academic Data Use Agreement
├── LICENSE                            # CC BY-NC-SA 4.0 dataset license notice
├── verify_dataset.py                  # Automated completeness & SHA-256 verification script
├── previews/                          # High-resolution 3D dataset & segmentation overview figures
├── metadata/
│   ├── classes.json                   # 7-class taxonomy, Chinese/English names, RGB palette
│   ├── dataset_stats.csv              # Per-tile vertex, face, edge, area, and class counts
│   ├── split_manifest.json            # Full per-tile bounding boxes, texture counts, & area stats
│   ├── splits.csv                     # Master relative-path manifest for all 33 tiles
│   ├── train.txt                      # 19 training tile IDs
│   ├── validate.txt                   # 7 validation tile IDs
│   ├── test.txt                       # 7 held-out test tile IDs
│   ├── label_scarcity_splits.json     # Stratified 25% (5-tile) and 50% (10-tile) training subsets
│   └── sha256_manifest.txt            # SHA-256 checksums for all metadata, docs, PLY, and NPZ files
├── meshes/
│   ├── train/                         # 19 binary .ply textured meshes + paired UV .jpg atlases
│   ├── validate/                      # 7 binary .ply textured meshes + paired UV .jpg atlases
│   └── test/                          # 7 binary .ply textured meshes + paired UV .jpg atlases
└── cache_rich/
    ├── train/                         # 19 precomputed lossless .npz caches
    ├── validate/                      # 7 precomputed lossless .npz caches
    └── test/                          # 7 precomputed lossless .npz caches
```

Each `cache_rich/<split>/<tile>.npz` stores aligned arrays for all $F$ faces and $E$ directed dual edges:

| Array Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `centroids` | `(F, 3)` | `float32` | Triangle centroids in local metric coordinates (m) |
| `normals` | `(F, 3)` | `float32` | Unit outward triangle normals |
| `areas` | `(F,)` | `float32` | Triangle 3D surface areas ($\text{m}^2$) |
| `edge_lens` | `(F, 3)` | `float32` | Three triangle edge lengths (m) |
| `verts_rel` | `(F, 3, 3)` | `float32` | Centroid-relative triangle vertex offsets (m) |
| `bary15_rgb` | `(F, 15, 3)` | `uint8` | 15-point order-4 $T_4$ barycentric UV RGB samples (`0..255`) |
| `dual_edge_index` | `(2, E)` | `int32` | Directed shared-edge dual-graph connectivity `(src, dst)` |
| `dual_edge_attr` | `(E, 7)` | `float32` | `[dx, dy, dz, dist, n_i.n_j, ||n_i x n_j||, log(a_j/a_i)]` |
| `labels` | `(F,)` | `int8` | Face semantic class IDs in `{0..6}` (`-1` for ignore) |
| `bbox_min`, `bbox_max` | `(3,)` | `float32` | Tile axis-aligned bounding box extents |

---

## 5. License & Access Governance

- **License**: `CC BY-NC-SA 4.0` governed by the bilingual [DATA_USE_AGREEMENT.md](DATA_USE_AGREEMENT.md) (strictly non-commercial academic research and cultural heritage conservation; no commercial use or unauthorized redistribution).
- **Dataset & Pretrained Weights (Hugging Face Gated Access, Manual Approval):** <https://huggingface.co/datasets/TanWeiJie123/MingWall3D>
- **Access Approval Policy / 审批说明:** Access requests will be reviewed and approved **only after formal publication of the associated paper**; requests submitted prior to publication will not be approved.（本数据集将在对应论文正式发表后开放审批获取，论文发表前不予审批通过。）
- **Permanent Dataset DOI:** <https://doi.org/10.57967/hf/12486>
- **Official Code Repository:** <https://github.com/Greatwallmaker/TopoSSMFormer>
