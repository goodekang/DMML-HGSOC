"""Train / validate loops for DMML and unimodal heads on cached tile bags."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .data.dataset import move_batch
from .losses import dmml_loss, path_pretrain_loss
from .metrics import binary_auc, harrell_cindex
from .optim import clip_grad_, current_lr
from .survival import risk_from_logits


def _maybe_amp(device: torch.device, enabled: bool):
    use = bool(enabled and device.type == "cuda")
    return use, (GradScaler(enabled=use) if use else None)


def forward_model(model, batch, device):
    batch = move_batch(batch, device)
    return model(
        batch["tiles"],
        batch["tile_mask"],
        batch["rad"],
        batch["clin"],
        ct_available=batch["ct_available"],
        wsi_available=batch["wsi_available"],
    ), batch


def compute_loss(out, batch, phase: str, surv_w: float, wd: float, model, bin_months: float = 6.0):
    params = [p for p in model.parameters() if p.requires_grad]
    if phase == "pretrain":
        return path_pretrain_loss(out["logit_resp"], batch["y_resp"], wd=wd, params=params)
    return dmml_loss(
        out["logit_resp"],
        batch["y_resp"],
        out["logit_surv"],
        batch["os_months"],
        batch["os_event"],
        surv_w=surv_w,
        wd=wd,
        params=params,
        bin_months=bin_months,
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    device: torch.device,
    phase: str = "joint",
    surv_w: float = 0.5,
    wd: float = 1e-4,
    grad_clip: float = 1.0,
    amp: bool = True,
    log_every: int = 8,
    logger=None,
    epoch: int = 1,
    n_epochs: int = 1,
    bin_months: float = 6.0,
) -> dict:
    model.train()
    use_amp, scaler = _maybe_amp(device, amp)
    losses, bces, nlls = [], [], []
    grad_norms = []
    t0 = time.perf_counter()
    n_batches = len(loader)
    pbar = tqdm(loader, desc=f"{phase} {epoch}/{n_epochs}", leave=False)
    for bi, batch in enumerate(pbar, start=1):
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            out, batch = forward_model(model, batch, device)
            loss, parts = compute_loss(out, batch, phase, surv_w, wd, model, bin_months=bin_months)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gn = clip_grad_(model, grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gn = clip_grad_(model, grad_clip)
            optimizer.step()
        losses.append(float(loss.detach()))
        bces.append(parts.get("bce", float("nan")))
        nlls.append(parts.get("nll", float("nan")))
        grad_norms.append(gn)
        pbar.set_postfix(loss=f"{losses[-1]:.4f}", gn=f"{gn:.2f}")
        if logger is not None and (bi == 1 or bi % log_every == 0 or bi == n_batches):
            logger.info(
                f"{phase} epoch {epoch:02d}/{n_epochs}  batch {bi:03d}/{n_batches}  "
                f"loss={losses[-1]:.4f}  bce={bces[-1]:.4f}  nll={nlls[-1]:.4f}  "
                f"grad_norm={gn:.3f}  lr={current_lr(optimizer):.3e}"
            )
    elapsed = time.perf_counter() - t0
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "bce": float(np.mean(bces)) if bces else float("nan"),
        "nll": float(np.mean(nlls)) if nlls else float("nan"),
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "seconds": elapsed,
        "lr": current_lr(optimizer),
    }


@torch.no_grad()
def validate(
    model,
    loader,
    device: torch.device,
    phase: str = "joint",
    surv_w: float = 0.5,
    wd: float = 0.0,
    bin_months: float = 6.0,
) -> dict:
    model.eval()
    losses = []
    y_true, y_score, risks, times, events = [], [], [], [], []
    for batch in loader:
        out, batch = forward_model(model, batch, device)
        loss, _parts = compute_loss(out, batch, phase, surv_w, wd, model, bin_months=bin_months)
        losses.append(float(loss.detach()))
        y_true.append(batch["y_resp"].detach().cpu().numpy())
        y_score.append(torch.sigmoid(out["logit_resp"]).detach().cpu().numpy())
        risks.append(risk_from_logits(out["logit_surv"]).detach().cpu().numpy())
        times.append(batch["os_months"].detach().cpu().numpy())
        events.append(batch["os_event"].detach().cpu().numpy())
    y_true = np.concatenate(y_true) if y_true else np.zeros(0)
    y_score = np.concatenate(y_score) if y_score else np.zeros(0)
    risks = np.concatenate(risks) if risks else np.zeros(0)
    times = np.concatenate(times) if times else np.zeros(0)
    events = np.concatenate(events) if events else np.zeros(0)
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "auc": binary_auc(y_true, y_score),
        "cindex": harrell_cindex(times, events, risks),
        "n": int(len(y_true)),
    }


def run_epochs(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    phase: str,
    surv_w: float,
    wd: float,
    patience: int,
    grad_clip: float,
    amp: bool,
    logger,
    on_epoch: Callable | None = None,
    bin_months: float = 6.0,
) -> dict:
    best = {"auc": -1.0, "epoch": 0, "cindex": float("nan"), "state": None}
    stale = 0
    history = []
    for epoch in range(1, int(epochs) + 1):
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            phase=phase,
            surv_w=surv_w,
            wd=wd,
            grad_clip=grad_clip,
            amp=amp,
            logger=logger,
            epoch=epoch,
            n_epochs=epochs,
            bin_months=bin_months,
        )
        va = validate(model, val_loader, device, phase=phase, surv_w=surv_w, wd=0.0, bin_months=bin_months)
        if scheduler is not None:
            scheduler.step()
        row = {
            "phase": phase,
            "epoch": epoch,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "val_auc": va["auc"],
            "val_cindex": va["cindex"],
            "lr": tr["lr"],
            "grad_norm": tr["grad_norm"],
            "seconds": tr["seconds"],
        }
        history.append(row)
        star = ""
        if np.isfinite(va["auc"]) and va["auc"] > best["auc"]:
            best = {
                "auc": float(va["auc"]),
                "epoch": epoch,
                "cindex": float(va["cindex"]),
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            stale = 0
            star = " *"
        else:
            stale += 1
        if logger is not None:
            logger.info(
                f"epoch {epoch:02d}/{epochs}  train_loss={tr['loss']:.4f}  val_loss={va['loss']:.4f}  "
                f"val_auc={va['auc']:.4f}  val_cindex={va['cindex']:.4f}  "
                f"lr={tr['lr']:.3e}  grad_norm={tr['grad_norm']:.3f}{star}"
            )
        if on_epoch is not None:
            on_epoch(epoch, row, best)
        if stale >= int(patience) > 0:
            if logger is not None:
                logger.info(f"early stop after {patience} epochs without val AUC gain (best={best['auc']:.4f})")
            break
    return {"best": best, "history": history}
