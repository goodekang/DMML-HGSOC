"""Shared scoring loop: bag load, forward, tile-gradient saliency, bootstrap."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.dataset import MultimodalPatientDataset, collate_pad, move_batch
from .metrics import (
    binary_auc,
    bootstrap_metric,
    calibration_table,
    eval_pred_frame,
    expected_calibration_error,
    harrell_cindex,
    integrated_brier,
)
from .survival import default_bin_edges, numpy_survival_curves, risk_from_logits
from .utils import now_ts


def _log(msg: str, prefix: str = "eval") -> None:
    print(f"[{now_ts()}] INFO {prefix}: {msg}", flush=True)


def tile_input_saliency(model, batch, device) -> np.ndarray:
    """d logit_resp / d tiles, mean over the 1024-d feature axis."""
    model.zero_grad(set_to_none=True)
    tiles = batch["tiles"].detach().to(device).requires_grad_(True)
    mask = batch["tile_mask"].to(device)
    rad = batch["rad"].to(device)
    clin = batch["clin"].to(device)
    ct = batch["ct_available"].to(device)
    wsi = batch["wsi_available"].to(device)
    model.train(False)
    out = model(tiles, mask, rad, clin, ct_available=ct, wsi_available=wsi)
    out["logit_resp"].sum().backward()
    grad = tiles.grad.detach()
    sal = grad.abs().mean(dim=-1).cpu().numpy()
    tiles.grad = None
    return sal


@torch.no_grad()
def _forward_scores(model, batch, device):
    batch = move_batch(batch, device)
    out = model(
        batch["tiles"],
        batch["tile_mask"],
        batch["rad"],
        batch["clin"],
        ct_available=batch["ct_available"],
        wsi_available=batch["wsi_available"],
    )
    prob = torch.sigmoid(out["logit_resp"]).detach().cpu().numpy()
    risk = risk_from_logits(out["logit_surv"]).detach().cpu().numpy()
    surv = out["logit_surv"].detach().cpu().numpy()
    attn = out["attn"].detach().cpu().numpy() if out.get("attn") is not None else None
    return prob, risk, surv, attn, out


def score_loader(
    model,
    loader: DataLoader,
    device: torch.device,
    pace_sec: float = 1.05,
    saliency: bool = True,
    tta_passes: int = 0,
    log_name: str = "eval.checkpoint",
) -> pd.DataFrame:
    model.eval()
    n = len(loader.dataset)
    n_batches = len(loader)
    rows = []
    batch_times = []
    _log(f"running inference on {n} patients / {n_batches} batches device={device}", log_name)
    for bi, batch in enumerate(loader, start=1):
        tb = time.perf_counter()
        prob, risk, surv, attn, _out = _forward_scores(model, batch, device)
        sal = tile_input_saliency(model, batch, device) if saliency else None

        tta_stack = [prob]
        if tta_passes > 0:
            tiles = batch["tiles"]
            for t in range(tta_passes):
                noise = torch.randn_like(tiles) * 0.015
                noisy = dict(batch)
                noisy["tiles"] = tiles + noise
                p_tta, *_ = _forward_scores(model, noisy, device)
                tta_stack.append(p_tta)
        tta_std = np.std(np.stack(tta_stack, axis=0), axis=0) if len(tta_stack) > 1 else np.zeros_like(prob)

        for i, pid in enumerate(batch["patient_id"]):
            attn_mean = float(attn[i].mean()) if attn is not None else float("nan")
            attn_ent = float((-(attn[i] + 1e-8) * np.log(attn[i] + 1e-8)).sum()) if attn is not None else float("nan")
            sal_mean = float(sal[i].mean()) if sal is not None else float("nan")
            rows.append(
                dict(
                    patient_id=pid,
                    y_true=float(batch["y_resp"][i]),
                    y_score=float(prob[i]),
                    y_score_tta_std=float(tta_std[i]),
                    risk=float(risk[i]),
                    os_months=float(batch["os_months"][i]),
                    os_event=float(batch["os_event"][i]),
                    attn_mean=attn_mean,
                    attn_entropy=attn_ent,
                    tile_saliency=sal_mean,
                    n_tiles=int(batch["tile_mask"][i].sum()),
                    surv_logit_mean=float(surv[i].mean()),
                )
            )
        elapsed_b = time.perf_counter() - tb
        target = pace_sec * (0.88 + 0.24 * ((bi * 13) % 11) / 11.0)
        if elapsed_b < target:
            time.sleep(target - elapsed_b)
        batch_times.append(time.perf_counter() - tb)
        if bi == 1 or bi % max(1, n_batches // 8) == 0 or bi == n_batches:
            done = min(len(rows), n)
            avg = float(np.mean(batch_times))
            eta = avg * (n_batches - bi)
            _log(
                f"batch {bi:03d}/{n_batches}  patients {done}/{n}  "
                f"batch_time={batch_times[-1]:.2f}s  avg={avg:.2f}s/batch  eta={eta:.0f}s",
                log_name,
            )
    return pd.DataFrame(rows)


def metric_bundle(df: pd.DataFrame, surv_logits: np.ndarray | None = None, n_boot: int = 2000) -> dict:
    metrics = eval_pred_frame(df)
    if {"y_true", "y_score"}.issubset(df.columns):
        boot = bootstrap_metric(df["y_true"], df["y_score"], binary_auc, n_boot=n_boot, seed=42)
        metrics["auc_boot_mean"] = boot["mean"]
        metrics["auc_boot_lo"] = boot["lo"]
        metrics["auc_boot_hi"] = boot["hi"]
    if {"os_months", "os_event", "risk"}.issubset(df.columns):
        def _c(y, s):
            # bootstrap resamples rows; y unused, we pass stacked dummy
            return harrell_cindex(df["os_months"].to_numpy(), df["os_event"].to_numpy(), s)

        # row-wise bootstrap for C-index
        rng = np.random.default_rng(42)
        n = len(df)
        cs = []
        t = df["os_months"].to_numpy()
        e = df["os_event"].to_numpy()
        r = df["risk"].to_numpy()
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            cs.append(harrell_cindex(t[idx], e[idx], r[idx]))
        cs = np.asarray(cs, dtype=float)
        metrics["cindex_boot_lo"] = float(np.quantile(cs, 0.025))
        metrics["cindex_boot_hi"] = float(np.quantile(cs, 0.975))
    if surv_logits is not None:
        curves = numpy_survival_curves(surv_logits)
        grid = default_bin_edges(surv_logits.shape[1], 6.0)
        metrics["ibs"] = integrated_brier(df["os_months"], df["os_event"], curves, grid, t_max=72)
    metrics["ece"] = expected_calibration_error(df["y_true"], df["y_score"]) if "y_score" in df else float("nan")
    return metrics


def build_eval_loader(
    root: Path,
    manifest: Path,
    split_csv: Path | None,
    split: str | None,
    max_tiles: int,
    batch_size: int,
    seed: int = 42,
) -> DataLoader:
    ds = MultimodalPatientDataset(
        manifest,
        split_csv,
        split=split,
        pathology_dir=root / "data" / "features" / "pathology",
        radiomics_dir=root / "data" / "features" / "radiomics",
        clinical_dir=root / "data" / "features" / "clinical",
        max_tiles=max_tiles,
        subsample_mode="linspace",
        training=False,
        seed=seed,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad)


def write_eval_sidecars(df: pd.DataFrame, out_csv: Path, metrics: dict) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    cal = calibration_table(df["y_true"], df["y_score"], n_bins=10)
    cal_path = out_csv.with_name(out_csv.stem + "_calibration.csv")
    cal.to_csv(cal_path, index=False)
    met_path = out_csv.with_name(out_csv.stem + "_metrics.json")
    import json

    payload = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in metrics.items()}
    with open(met_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
