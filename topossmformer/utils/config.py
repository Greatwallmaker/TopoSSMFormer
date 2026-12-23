"""Configuration loader, deterministic seeding, and batch device transfer."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch
import yaml


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move all tensors inside a collated batch dict to the target device."""
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }
