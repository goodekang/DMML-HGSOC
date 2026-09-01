"""Unimodal heads that share the same batch contract as DMMLModel.forward."""

from __future__ import annotations

import torch
import torch.nn as nn

from .abmil import GatedABMIL
from .dmml import ClinicalMLP, RadiomicsProjector


class PathologyOnlyModel(nn.Module):
    """Gated ABMIL + response / survival heads (no fusion transformer)."""

    def __init__(self, path_dim: int = 1024, d_model: int = 256, n_surv_bins: int = 12, dropout: float = 0.15):
        super().__init__()
        self.pathology = GatedABMIL(path_dim, attn_dim=d_model, out_dim=d_model, dropout=dropout)
        self.head_resp = nn.Linear(d_model, 1)
        self.head_surv = nn.Linear(d_model, n_surv_bins)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        tiles: torch.Tensor,
        tile_mask: torch.Tensor | None,
        rad: torch.Tensor | None = None,
        clin: torch.Tensor | None = None,
        ct_available: torch.Tensor | None = None,
        wsi_available: torch.Tensor | None = None,
    ):
        z, attn = self.pathology(tiles, tile_mask)
        if wsi_available is not None:
            z = z * wsi_available.view(-1, 1)
        z = self.drop(z)
        return {
            "logit_resp": self.head_resp(z).squeeze(-1),
            "logit_surv": self.head_surv(z),
            "attn": attn,
            "z_fused": z,
        }

    def param_summary(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return f"Trainable {n:,} | pathology-only ABMIL"


class ClinicalOnlyModel(nn.Module):
    def __init__(self, in_dim: int = 8, d_model: int = 256, n_surv_bins: int = 12):
        super().__init__()
        self.clinical = ClinicalMLP(in_dim, d_model)
        self.head_resp = nn.Linear(d_model, 1)
        self.head_surv = nn.Linear(d_model, n_surv_bins)

    def forward(
        self,
        tiles: torch.Tensor,
        tile_mask: torch.Tensor | None,
        rad: torch.Tensor | None = None,
        clin: torch.Tensor | None = None,
        ct_available: torch.Tensor | None = None,
        wsi_available: torch.Tensor | None = None,
    ):
        z = self.clinical(clin)
        return {
            "logit_resp": self.head_resp(z).squeeze(-1),
            "logit_surv": self.head_surv(z),
            "attn": None,
            "z_fused": z,
        }

    def param_summary(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return f"Trainable {n:,} | clinical MLP"


class RadiomicsOnlyModel(nn.Module):
    def __init__(self, n_feat: int = 18, d_model: int = 256, n_surv_bins: int = 12):
        super().__init__()
        self.radiomics = RadiomicsProjector(n_feat, d_model)
        self.head_resp = nn.Linear(d_model, 1)
        self.head_surv = nn.Linear(d_model, n_surv_bins)

    def forward(
        self,
        tiles: torch.Tensor,
        tile_mask: torch.Tensor | None,
        rad: torch.Tensor | None = None,
        clin: torch.Tensor | None = None,
        ct_available: torch.Tensor | None = None,
        wsi_available: torch.Tensor | None = None,
    ):
        z = self.radiomics(rad)
        if ct_available is not None:
            z = z * ct_available.view(-1, 1)
        return {
            "logit_resp": self.head_resp(z).squeeze(-1),
            "logit_surv": self.head_surv(z),
            "attn": None,
            "z_fused": z,
        }

    def param_summary(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        return f"Trainable {n:,} | radiomics projector"
