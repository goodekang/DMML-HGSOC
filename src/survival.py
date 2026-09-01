"""Discrete-time survival helpers (12 bins × 6 months)."""

from __future__ import annotations

import numpy as np
import torch


def default_bin_edges(n_bins: int = 12, bin_months: float = 6.0) -> np.ndarray:
    return (np.arange(n_bins) + 1) * float(bin_months)


def hazards_from_logits(logit_surv: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logit_surv)


def survival_from_hazards(hazards: torch.Tensor) -> torch.Tensor:
    """S(t) = prod_{u<=t} (1 - h_u), shape [B, T]."""
    return torch.cumprod(1.0 - hazards.clamp(1e-6, 1 - 1e-6), dim=-1)


def survival_from_logits(logit_surv: torch.Tensor) -> torch.Tensor:
    return survival_from_hazards(hazards_from_logits(logit_surv))


def risk_from_logits(logit_surv: torch.Tensor) -> torch.Tensor:
    """Scalar risk used in the released dumps: sigmoid of mean hazard logit."""
    return torch.sigmoid(logit_surv.mean(dim=-1))


def landmark_survival(logit_surv: torch.Tensor, months: float, bin_months: float = 6.0) -> torch.Tensor:
    surv = survival_from_logits(logit_surv)
    idx = int(np.clip(np.ceil(months / bin_months) - 1, 0, surv.size(-1) - 1))
    return surv[:, idx]


def numpy_survival_curves(logit_surv: np.ndarray) -> np.ndarray:
    hazards = 1.0 / (1.0 + np.exp(-np.asarray(logit_surv, dtype=float)))
    return np.cumprod(1.0 - np.clip(hazards, 1e-6, 1 - 1e-6), axis=-1)


def time_to_bin(time_months, n_bins: int = 12, bin_months: float = 6.0) -> np.ndarray:
    idx = np.floor(np.asarray(time_months, dtype=float) / bin_months).astype(int)
    return np.clip(idx, 0, n_bins - 1)
