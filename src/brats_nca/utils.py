from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime(cfg: dict) -> torch.device:
    train_cfg = cfg.get("train", {})
    if torch.cuda.is_available():
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = bool(train_cfg.get("tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(train_cfg.get("tf32", True))
        torch.backends.cudnn.benchmark = bool(train_cfg.get("benchmark", True))
        return torch.device("cuda")
    return torch.device("cpu")


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dir(path: str | os.PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
