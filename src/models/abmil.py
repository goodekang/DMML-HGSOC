"""Gated attention-based MIL aggregator for UNI patch embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedABMIL(nn.Module):
    """Ilse et al. gated attention pooling, then 1024→512→256 projection.

    Attention:
        a_k = softmax( w^T ( tanh(V h_k) ⊙ σ(U h_k) ) )
        z   = Σ_k a_k h_k
    """

    def __init__(self, in_dim: int = 1024, attn_dim: int = 256, out_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.attn_dim = attn_dim
        self.out_dim = out_dim
        self.V = nn.Linear(in_dim, attn_dim, bias=False)
        self.U = nn.Linear(in_dim, attn_dim, bias=False)
        self.w = nn.Linear(attn_dim, 1, bias=False)
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def attention_logits(self, H: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        A = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))).squeeze(-1)
        if mask is not None:
            A = A.masked_fill(~mask, -1e9)
        return A

    def forward(self, H: torch.Tensor, mask: torch.Tensor | None = None):
        # H: [B, K, D]
        A = self.attention_logits(H, mask)
        a = torch.softmax(A, dim=-1)
        a = self.attn_drop(a)
        z = torch.einsum("bk,bkd->bd", a, H)
        return self.proj(z), a

    @staticmethod
    def attention_entropy(attn: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        a = attn.clamp_min(1e-8)
        if mask is not None:
            a = a * mask.float()
            a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return -(a * a.log()).sum(dim=-1)


class MeanPoolMIL(nn.Module):
    """Fallback aggregator used for bag-level probes."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.ReLU(inplace=True))

    def forward(self, H: torch.Tensor, mask: torch.Tensor | None = None):
        if mask is None:
            z = H.mean(dim=1)
        else:
            w = mask.float().unsqueeze(-1)
            z = (H * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return self.proj(z), None
