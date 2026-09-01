"""AdamW + cosine schedule used for pathology pretrain and joint fusion."""

from __future__ import annotations

import math

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def _trainable(params):
    return [p for p in params if getattr(p, "requires_grad", False)]


def build_optimizer(module_or_params, lr: float = 1e-4, weight_decay: float = 1e-5, betas=(0.9, 0.999)) -> AdamW:
    if hasattr(module_or_params, "parameters"):
        params = list(module_or_params.parameters())
    else:
        params = list(module_or_params)
    decay, no_decay = [], []
    for p in _trainable(params):
        if p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise ValueError("no trainable parameters for AdamW")
    return AdamW(groups, lr=lr, betas=betas)


def cosine_with_warmup(optimizer, epochs: int, warmup_epochs: int = 2, min_lr_ratio: float = 0.01) -> LambdaLR:
    epochs = max(int(epochs), 1)
    warmup = max(int(warmup_epochs), 0)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def current_lr(optimizer) -> float:
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0]["lr"])


def clip_grad_(model, max_norm: float = 1.0) -> float:
    if max_norm is None or max_norm <= 0:
        return 0.0
    params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not params:
        return 0.0
    return float(torch.nn.utils.clip_grad_norm_(params, max_norm))
