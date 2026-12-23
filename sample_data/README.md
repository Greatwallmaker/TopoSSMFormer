# Bundled Sample Data (`sample_data/`)

`Tile_S04_+010_mini.npz` is a compact `16,384`-face (`2.30 MiB` / `2.42 MB`) real photogrammetric textured mesh crop extracted from held-out MingWall3D test tile `Tile_S04_+010` (Laiyuan Ming Great Wall, Zone S04). It contains:

- Face geometry (`centroids`, `normals`, `areas`, `edge_lens`, `verts_rel`)
- Lossless 15-point order-4 barycentric UV RGB samples (`bary15_rgb`, shape `(16384, 15, 3)`)
- Induced shared-edge mesh dual graph (`dual_edge_index` with `48,742` directed edges, `dual_edge_attr` of 7 dimensions)
- Face-level 7-class ground-truth labels (`labels`) spanning `background`, `rampart_walkway`, `ascent_stairs`, `brick_wall`, `stone_wall`, and `parapet`

This bundled crop allows anyone to verify installation, checkpoint loading, and GPU inference without downloading the full dataset:

```bash
python tools/verify_install.py
python tools/benchmark_efficiency.py --tile sample_data/Tile_S04_+010_mini.npz
```
