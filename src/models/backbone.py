"""Pathology backbone adapter.

In this frozen-feature tree, UNI ViT-L/16 is treated as an offline encoder:
tile bags are read from ``data/features/pathology/*.npy``. If a local Hugging
Face cache is present, ``try_load_uni`` reports availability but is not required
for evaluation dumps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..data.sampling import linspace_indices


class CachedTileEncoder(nn.Module):
    """Identity wrapper over pre-extracted UNI tile embeddings (1024-d)."""

    def __init__(self, feature_dir: str | Path = "data/features/pathology"):
        super().__init__()
        self.feature_dir = Path(feature_dir)

    def bag_path(self, patient_id: str) -> Path:
        return self.feature_dir / f"{patient_id}.npy"

    def has_patient(self, patient_id: str) -> bool:
        return self.bag_path(patient_id).exists()

    def load_numpy(self, patient_id: str, max_tiles: int | None = 256) -> np.ndarray:
        path = self.bag_path(patient_id)
        if not path.exists():
            return np.zeros((8, 1024), dtype=np.float32)
        x = np.load(path).astype(np.float32)
        if max_tiles is not None and x.shape[0] > max_tiles:
            x = x[linspace_indices(x.shape[0], max_tiles)]
        return x

    def bag_stats(self, patient_id: str) -> dict:
        x = self.load_numpy(patient_id, max_tiles=None)
        return {
            "patient_id": patient_id,
            "n_tiles": int(x.shape[0]),
            "dim": int(x.shape[1]) if x.ndim == 2 else 0,
            "l2_mean": float(np.linalg.norm(x, axis=1).mean()) if x.size else 0.0,
            "exists": self.has_patient(patient_id),
        }

    def forward_patient(self, patient_id: str, max_tiles: int = 256) -> torch.Tensor:
        return torch.from_numpy(self.load_numpy(patient_id, max_tiles=max_tiles))

    def forward(self, patient_ids: list[str], max_tiles: int = 256) -> list[torch.Tensor]:
        return [self.forward_patient(pid, max_tiles=max_tiles) for pid in patient_ids]


def try_load_uni(repo_id: str = "MahmoodLab/UNI"):
    """Optional public UNI handle. Returns (None, reason) if unavailable."""
    try:
        import timm  # noqa: F401
    except Exception as exc:  # pragma: no cover
        return None, f"timm missing: {exc}"
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    marker = cache / ("models--" + repo_id.replace("/", "--"))
    if not marker.exists():
        return None, "UNI snapshot not in local HF cache; using CachedTileEncoder"
    return CachedTileEncoder(), f"local UNI cache at {marker.name}"


def describe_encoder() -> str:
    handle, reason = try_load_uni()
    if handle is None:
        return f"CachedTileEncoder ({reason})"
    return reason
