#!/usr/bin/env python3
"""Unified 150-epoch training script for TopoSSMFormer on MingWall3D, SUM, and seMet."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from topossmformer.datasets import DATASET_META, UnifiedRichMeshDataset, collate_mesh_crops
from topossmformer.losses import UnifiedMeshLoss
from topossmformer.models import TopoSSMFormer
from topossmformer.utils import (
    evaluate_predictions,
    load_yaml_config,
    move_batch_to_device,
    predict_tile_full,
    seed_everything,
)


@torch.no_grad()
def evaluate_dataset(
    model: TopoSSMFormer,
    dataset: UnifiedRichMeshDataset,
    device: torch.device,
    use_amp: bool = True,
    overlap_ratio: float = 0.25,
    tta_rots: int = 1,
) -> tuple[Dict, Dict[str, np.ndarray]]:
    preds_by_name: Dict[str, np.ndarray] = {}
    for tile in dataset.tiles:
        preds, _ = predict_tile_full(
            model=model,
            tile=tile,
            num_classes=dataset.num_classes,
            crop_faces=dataset.crop_faces,
            device=device,
            use_amp=use_amp,
            overlap_ratio=overlap_ratio,
            tta_rots=tta_rots,
        )
        preds_by_name[tile["name"]] = preds

    metrics = evaluate_predictions(
        tiles=dataset.tiles,
        preds_by_name=preds_by_name,
        num_classes=dataset.num_classes,
        class_names=dataset.meta["class_names"],
        ignore_index=dataset.ignore_index,
    )
    return metrics, preds_by_name


class _SeededWorkerInit:
    """Top-level picklable DataLoader worker initializer (safe on Linux fork & Windows/macOS spawn)."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def __call__(self, worker_id: int) -> None:
        wseed = self.seed + 10007 * (worker_id + 1)
        random.seed(wseed)
        np.random.seed(wseed % (2**32 - 1))
        wi = torch.utils.data.get_worker_info()
        if wi is not None and hasattr(wi.dataset, "rng"):
            wi.dataset.rng = np.random.default_rng(wseed)


def _load_tile_list(path: str, key: Optional[str] = None) -> List[str]:
    """Load training tile names from a plain-text file (1 name/line) or JSON split manifest."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return [str(x) for x in obj]
        if isinstance(obj, dict):
            if key is None:
                raise ValueError(f"--tile-list-key is required for dict JSON {path}; keys={list(obj)}")
            val = obj[key]
            if isinstance(val, dict) and "tiles" in val:
                val = val["tiles"]
            return [str(x) for x in val]
        raise ValueError(f"Unsupported JSON format in {path}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train TopoSSMFormer from a YAML configuration.")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    ap.add_argument("--data-dir", type=str, default=None, help="Override dataset.cache_dir.")
    ap.add_argument("--output-dir", type=str, required=True, help="Directory for checkpoints & logs.")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--voxel-size", type=float, default=None, help="Override model.voxel_size.")
    ap.add_argument("--num-workers", type=int, default=None, help="Override train.num_workers.")
    ap.add_argument("--tile-list", type=str, default=None, help="Optional .txt/.json subset of training tile names.")
    ap.add_argument("--tile-list-key", type=str, default=None, help="Key inside --tile-list JSON (e.g. 'subset_25pct_5tiles').")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", type=str, default=None, help="Path to last.pt checkpoint to resume.")
    ap.add_argument("--save-preds", action="store_true", help="Save test .npy predictions.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    tr_cfg = cfg["train"]
    ev_cfg = cfg.get("eval", {})

    dataset_name = ds_cfg["name"]
    cache_dir = args.data_dir or ds_cfg["cache_dir"]
    crop_faces = int(ds_cfg["crop_faces"])
    crops_per_tile = int(ds_cfg["crops_per_tile"])
    epochs = int(args.epochs or tr_cfg["epochs"])
    batch_size = int(args.batch_size or tr_cfg["batch_size"])
    grad_accum = int(args.grad_accum or tr_cfg["grad_accum"])
    lr = float(args.lr or tr_cfg["lr"])
    weight_decay = float(tr_cfg.get("weight_decay", 1e-2))
    warmup_epochs = int(tr_cfg.get("warmup_epochs", 5))
    eval_every = int(tr_cfg.get("eval_every", 10))
    num_workers = int(args.num_workers if args.num_workers is not None else tr_cfg.get("num_workers", 4))
    seed = int(args.seed if args.seed is not None else tr_cfg.get("seed", 42))
    voxel_size = float(args.voxel_size if args.voxel_size is not None else m_cfg["voxel_size"])
    # Persist effective CLI overrides into cfg so saved checkpoints record exact runtime hyperparameters.
    m_cfg["voxel_size"] = voxel_size
    tr_cfg["epochs"] = epochs
    tr_cfg["batch_size"] = batch_size
    tr_cfg["grad_accum"] = grad_accum
    tr_cfg["lr"] = lr
    tr_cfg["seed"] = seed
    use_amp = bool(tr_cfg.get("amp_bf16", True))
    overlap_ratio = float(ev_cfg.get("overlap_ratio", 0.25))
    tta_rots = int(ev_cfg.get("tta_rots", 1))
    train_tile_names = _load_tile_list(args.tile_list, args.tile_list_key) if args.tile_list else None

    seed_everything(seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = DATASET_META[dataset_name]
    print(
        f"[INIT] dataset={dataset_name} epochs={epochs} bs={batch_size}x{grad_accum} "
        f"lr={lr} crop_faces={crop_faces} voxel_size={voxel_size} seed={seed}",
        flush=True,
    )

    t0 = time.time()
    train_ds = UnifiedRichMeshDataset(
        cache_dir, dataset_name, "train", crop_faces=crop_faces,
        crops_per_tile=crops_per_tile, augment=True, seed=seed,
        tile_names=train_tile_names,
    )
    val_ds = UnifiedRichMeshDataset(
        cache_dir, dataset_name, "validate", crop_faces=crop_faces,
        crops_per_tile=1, augment=False, seed=seed,
    )
    test_ds = UnifiedRichMeshDataset(
        cache_dir, dataset_name, "test", crop_faces=crop_faces,
        crops_per_tile=1, augment=False, seed=seed,
    )
    print(
        f"[DATA] Loaded caches in {time.time() - t0:.1f}s | train={len(train_ds.tiles)} tiles "
        f"({len(train_ds)} crops/ep), val={len(val_ds.tiles)}, test={len(test_ds.tiles)}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mesh_crops,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_SeededWorkerInit(seed),
    )

    model = TopoSSMFormer(
        num_classes=meta["num_classes"],
        voxel_size=voxel_size,
        geom_dim=int(m_cfg.get("geom_dim", 12)),
        edge_dim=int(m_cfg.get("edge_dim", 7)),
        face_dim=int(m_cfg.get("face_dim", 64)),
        cs=tuple(m_cfg.get("cs", [48, 96, 160, 224, 288])),
        patch_size=int(m_cfg.get("patch_size", 256)),
        state_dim=int(m_cfg.get("state_dim", 16)),
        chunk_size=int(m_cfg.get("chunk_size", 64)),
        drop_path=float(m_cfg.get("drop_path", 0.15)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] TopoSSMFormer | params={n_params / 1e6:.2f}M", flush=True)

    criterion = UnifiedMeshLoss(
        meta["num_classes"], train_ds.class_weights, meta["ignore_index"]
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_ep = math.ceil(len(train_loader) / max(grad_accum, 1))
    total_steps = epochs * steps_per_ep
    warmup_steps = min(warmup_epochs * steps_per_ep, max(total_steps // 10, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    best_val_miou = -1.0
    best_epoch = 0
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_miou = float(ck.get("best_val_miou", -1.0))
        best_epoch = int(ck.get("best_epoch", 0))
        print(f"[RESUME] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    hist_path = out_dir / "history.jsonl"
    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    train_start = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = ce_sum = dice_sum = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, batch_cpu in enumerate(train_loader):
            batch = move_batch_to_device(batch_cpu, device)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"
            ):
                out = model(batch)
                loss_d = criterion(out, batch)
                loss = loss_d["loss"]

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / grad_accum).backward()
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            loss_sum += float(loss.item())
            ce_sum += float(loss_d["ce"].item())
            dice_sum += float(loss_d["dice"].item())
            n_steps += 1

        ep_dt = time.time() - ep_t0
        cur_lr = optimizer.param_groups[0]["lr"]
        rec = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "loss": round(loss_sum / max(n_steps, 1), 4),
            "ce": round(ce_sum / max(n_steps, 1), 4),
            "dice": round(dice_sum / max(n_steps, 1), 4),
            "sec": round(ep_dt, 1),
        }

        do_eval = (
            epoch == 1
            or epoch % eval_every == 0
            or (epoch >= epochs - 25 and epoch % 5 == 0)
            or epoch == epochs
        )
        if do_eval:
            val_m, _ = evaluate_dataset(
                model, val_ds, device, use_amp=use_amp, overlap_ratio=overlap_ratio, tta_rots=1
            )
            val_miou = val_m["area_weighted"]["mIoU"]
            val_fmiou = val_m["face_weighted"]["mIoU"]
            val_bf1 = val_m["boundary"]["bF1"]
            rec["val_area_mIoU"] = round(val_miou, 2)
            rec["val_face_mIoU"] = round(val_fmiou, 2)
            rec["val_OA"] = round(val_m["area_weighted"]["OA"], 2)
            rec["val_bF1"] = val_bf1

            improved = val_miou > best_val_miou
            if improved:
                best_val_miou = val_miou
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "model_name": "TopoSSMFormer",
                        "config": cfg,
                        "best_val_miou": best_val_miou,
                        "val_metrics": val_m,
                    },
                    best_ckpt,
                )
            mark = " *BEST*" if improved else ""
            print(
                f"Ep {epoch:03d}/{epochs} | loss={rec['loss']:.4f} lr={cur_lr:.2e} ({ep_dt:.1f}s) | "
                f"VAL a-mIoU={val_miou:.2f} f-mIoU={val_fmiou:.2f} OA={rec['val_OA']:.2f} "
                f"bF1={val_bf1:.2f}{mark}",
                flush=True,
            )
        elif epoch % 5 == 0:
            print(
                f"Ep {epoch:03d}/{epochs} | loss={rec['loss']:.4f} lr={cur_lr:.2e} ({ep_dt:.1f}s)",
                flush=True,
            )

        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if epoch % 25 == 0 or epoch == epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val_miou": best_val_miou,
                    "best_epoch": best_epoch,
                    "config": cfg,
                },
                last_ckpt,
            )

    eval_ckpt = best_ckpt if best_ckpt.exists() else last_ckpt
    print(f"\n[TEST] Reloading checkpoint {eval_ckpt.name} (ep {best_epoch}, val a-mIoU={best_val_miou:.2f})...")
    ck = torch.load(eval_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    test_m, test_preds = evaluate_dataset(
        model, test_ds, device, use_amp=use_amp, overlap_ratio=overlap_ratio, tta_rots=1
    )
    print(
        f"[TEST 1x] a-mIoU={test_m['area_weighted']['mIoU']:.2f} | "
        f"f-mIoU={test_m['face_weighted']['mIoU']:.2f} | "
        f"OA={test_m['area_weighted']['OA']:.2f} | bF1={test_m['boundary']['bF1']:.2f}",
        flush=True,
    )

    test_tta_m = None
    if tta_rots > 1:
        test_tta_m, _ = evaluate_dataset(
            model, test_ds, device, use_amp=use_amp, overlap_ratio=overlap_ratio, tta_rots=tta_rots
        )
        print(
            f"[TEST {tta_rots}x TTA] a-mIoU={test_tta_m['area_weighted']['mIoU']:.2f} | "
            f"f-mIoU={test_tta_m['face_weighted']['mIoU']:.2f} | "
            f"OA={test_tta_m['area_weighted']['OA']:.2f} | bF1={test_tta_m['boundary']['bF1']:.2f}",
            flush=True,
        )

    if args.save_preds:
        pred_dir = out_dir / "test_preds"
        pred_dir.mkdir(exist_ok=True)
        for name, arr in test_preds.items():
            np.save(pred_dir / f"{name}.npy", arr.astype(np.int8))

    summary = {
        "dataset": dataset_name,
        "model": "TopoSSMFormer",
        "params_M": round(n_params / 1e6, 3),
        "best_epoch": best_epoch,
        "total_train_min": round((time.time() - train_start) / 60.0, 2),
        "val_best": ck["val_metrics"],
        "test_single": test_m,
        "test_tta": test_tta_m,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved summary -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
