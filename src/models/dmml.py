"""Deep Multimodal Learning (DMML) fusion model for HGSOC."""

from __future__ import annotations

import torch
import torch.nn as nn

from .abmil import GatedABMIL
from ..survival import landmark_survival, risk_from_logits, survival_from_logits


class ClinicalMLP(nn.Module):
    def __init__(self, in_dim: int = 8, d_model: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RadiomicsProjector(nn.Module):
    def __init__(self, n_feat: int = 18, d_model: int = 256):
        super().__init__()
        self.score = nn.Linear(n_feat, 1)
        self.proj = nn.Sequential(nn.Linear(1, d_model), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.score(x)
        return self.proj(s)


class DMMLModel(nn.Module):
    """Pathology ABMIL + radiomics token + clinical MLP, fused by a 2-layer transformer.

    Missing CT or WSI is zero-masked at the token (the same convention used when
    344/373 discovery patients lacked public matched CT).
    """

    def __init__(
        self,
        path_dim: int = 1024,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.15,
        n_radiomics: int = 18,
        n_clin: int = 8,
        n_surv_bins: int = 12,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_surv_bins = n_surv_bins
        self.pathology = GatedABMIL(path_dim, attn_dim=d_model, out_dim=d_model, dropout=0.0)
        self.radiomics = RadiomicsProjector(n_radiomics, d_model)
        self.clinical = ClinicalMLP(n_clin, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.head_resp = nn.Linear(d_model, 1)
        self.head_surv = nn.Linear(d_model, n_surv_bins)

    def encode_tokens(
        self,
        tiles: torch.Tensor,
        tile_mask: torch.Tensor | None,
        rad: torch.Tensor,
        clin: torch.Tensor,
        ct_available: torch.Tensor | None = None,
        wsi_available: torch.Tensor | None = None,
    ):
        z_path, attn = self.pathology(tiles, tile_mask)
        if wsi_available is not None:
            z_path = z_path * wsi_available.view(-1, 1)
        z_rad = self.radiomics(rad)
        if ct_available is not None:
            z_rad = z_rad * ct_available.view(-1, 1)
        z_clin = self.clinical(clin)
        return z_path, z_rad, z_clin, attn

    def fuse(self, z_path, z_rad, z_clin):
        B = z_path.size(0)
        cls = self.cls.expand(B, -1, -1)
        tokens = torch.stack([z_path, z_rad, z_clin], dim=1)
        seq = torch.cat([cls, tokens], dim=1)
        fused = self.fusion(seq)
        return fused[:, 0], fused

    def forward(
        self,
        tiles: torch.Tensor,
        tile_mask: torch.Tensor | None,
        rad: torch.Tensor,
        clin: torch.Tensor,
        ct_available: torch.Tensor | None = None,
        wsi_available: torch.Tensor | None = None,
    ):
        z_path, z_rad, z_clin, attn = self.encode_tokens(
            tiles, tile_mask, rad, clin, ct_available=ct_available, wsi_available=wsi_available
        )
        h, fused = self.fuse(z_path, z_rad, z_clin)
        logit_resp = self.head_resp(h).squeeze(-1)
        logit_surv = self.head_surv(h)
        return {
            "logit_resp": logit_resp,
            "logit_surv": logit_surv,
            "attn": attn,
            "z_fused": h,
            "z_path": z_path,
            "z_rad": z_rad,
            "z_clin": z_clin,
            "tokens": fused,
        }

    def predict_proba(self, *args, **kwargs) -> torch.Tensor:
        out = self.forward(*args, **kwargs)
        return torch.sigmoid(out["logit_resp"])

    def predict_risk(self, *args, **kwargs) -> torch.Tensor:
        out = self.forward(*args, **kwargs)
        return risk_from_logits(out["logit_surv"])

    def survival_curve(self, *args, **kwargs) -> torch.Tensor:
        out = self.forward(*args, **kwargs)
        return survival_from_logits(out["logit_surv"])

    def landmark(self, months: float, *args, bin_months: float = 6.0, **kwargs) -> torch.Tensor:
        out = self.forward(*args, **kwargs)
        return landmark_survival(out["logit_surv"], months, bin_months=bin_months)

    def set_train_phase(self, phase: str) -> None:
        """`pretrain` freezes fusion / radiomics / clinical; `joint` unfreezes all."""
        phase = phase.lower()
        trainable_all = phase != "pretrain"
        for p in self.radiomics.parameters():
            p.requires_grad = trainable_all
        for p in self.clinical.parameters():
            p.requires_grad = trainable_all
        for p in self.fusion.parameters():
            p.requires_grad = trainable_all
        self.cls.requires_grad = trainable_all
        for p in self.head_surv.parameters():
            p.requires_grad = trainable_all
        for p in self.pathology.parameters():
            p.requires_grad = True
        for p in self.head_resp.parameters():
            p.requires_grad = True

    def count_params(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        out = {
            "trainable": trainable,
            "fusion_total": total,
            "total_est": total,
            "encoder": "CachedTileEncoder",
        }
        try:
            from .backbone import try_load_uni

            handle, _reason = try_load_uni()
        except Exception:
            handle = None
        if handle is not None:
            out["frozen_backbone_est"] = 307_000_000
            out["total_est"] = total + 307_000_000
            out["encoder"] = "UNI ViT-L/16 (frozen, local cache)"
        return out

    def param_summary(self) -> str:
        c = self.count_params()
        parts = [f"Trainable {c['trainable']:,}", f"fusion {c['fusion_total']:,}", c.get("encoder", "")]
        if "frozen_backbone_est" in c:
            parts.insert(1, f"frozen_backbone_est {c['frozen_backbone_est']:,}")
        return " | ".join(p for p in parts if p)
