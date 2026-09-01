"""Shared run helpers: seeds, device, paths, logging, checkpoint I/O."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    return ROOT


def resolve_path(path: str | Path | None, root: Path | None = None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return (root or ROOT) / p


def load_yaml(path: str | Path) -> dict:
    path = resolve_path(path)
    if path is None or not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"expected a mapping in {path}")
    return cfg


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def resolve_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req in {"auto", "cuda", "gpu"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if req != "auto":
            print("CUDA requested but not available; falling back to CPU", flush=True)
    if req.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(req)
        print("CUDA device string requested but CUDA is unavailable; using CPU", flush=True)
    return torch.device("cpu")


def device_name(device: torch.device | str) -> str:
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
    return "cpu"


def gpu_mem_gb(device: torch.device | str | None = None) -> float:
    dev = torch.device(device or "cuda") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        return float(torch.cuda.max_memory_allocated(dev) / (1024**3))
    except Exception:
        return 0.0


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def setup_logger(name: str = "src.train", log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def default_log_dir() -> Path:
    day = datetime.now().strftime("%Y-%m-%d")
    return ROOT / "logs" / day


def count_trainable(module: torch.nn.Module) -> dict[str, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    frozen = total - trainable
    return {"trainable": int(trainable), "frozen": int(frozen), "total": int(total)}


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int = 0,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "epoch": int(epoch),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def dataloader_workers(requested: int | None = None) -> int:
    if requested is not None:
        return max(0, int(requested))
    if os.name == "nt":
        return 0
    return min(4, os.cpu_count() or 1)
