"""BCE response loss + discrete-time survival NLL (Zadeh & Schmid, 2020)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def discrete_surv_nll(
    logits: torch.Tensor,
    time_months: torch.Tensor,
    event: torch.Tensor,
    bin_months: float = 6.0,
) -> torch.Tensor:
    """logits: [B, T], hazard logits per bin."""
    B, T = logits.shape
    bin_idx = torch.clamp((time_months / bin_months).long(), 0, T - 1)
    hazards = torch.sigmoid(logits)
    surv = torch.cumprod(1.0 - hazards, dim=1)
    surv_prev = torch.cat([torch.ones(B, 1, device=logits.device), surv[:, :-1]], dim=1)
    gather_h = hazards.gather(1, bin_idx.view(-1, 1)).squeeze(1)
    gather_s = surv.gather(1, bin_idx.view(-1, 1)).squeeze(1)
    gather_sp = surv_prev.gather(1, bin_idx.view(-1, 1)).squeeze(1)
    nll = -(
        event * torch.log(gather_h * gather_sp + 1e-8)
        + (1.0 - event) * torch.log(gather_s + 1e-8)
    )
    return nll.mean()


def focal_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, gamma: float = 0.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if gamma <= 0:
        return bce.mean()
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1.0 - p)
    return ((1.0 - pt).pow(gamma) * bce).mean()


def l2_penalty(params, scale: float) -> torch.Tensor:
    params = [p for p in params]
    if scale <= 0 or not params:
        return torch.tensor(0.0)
    acc = torch.zeros((), device=params[0].device)
    for p in params:
        acc = acc + (p ** 2).sum()
    return scale * acc


def dmml_loss(
    logit_resp,
    y_resp,
    logit_surv,
    time_months,
    event,
    surv_w=0.5,
    wd=0.0,
    params=None,
    focal_gamma: float = 0.0,
    bin_months: float = 6.0,
):
    bce = focal_bce_with_logits(logit_resp, y_resp, gamma=focal_gamma)
    nll = discrete_surv_nll(logit_surv, time_months, event, bin_months=bin_months)
    loss = bce + surv_w * nll
    extras = {"bce": float(bce.detach()), "nll": float(nll.detach())}
    if wd > 0 and params is not None:
        pen = l2_penalty(params, wd)
        loss = loss + pen
        extras["l2"] = float(pen.detach())
    extras["loss"] = float(loss.detach())
    return loss, extras


def path_pretrain_loss(logit_resp, y_resp, wd=0.0, params=None):
    bce = F.binary_cross_entropy_with_logits(logit_resp, y_resp)
    loss = bce
    extras = {"bce": float(bce.detach()), "nll": 0.0}
    if wd > 0 and params is not None:
        pen = l2_penalty(params, wd)
        loss = loss + pen
        extras["l2"] = float(pen.detach())
    extras["loss"] = float(loss.detach())
    return loss, extras
