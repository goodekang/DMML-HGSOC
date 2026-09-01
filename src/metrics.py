"""Response and survival metrics used at train and eval time."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def _as_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def binary_auc(y_true, y_score) -> float:
    y = _as_1d(y_true)
    s = _as_1d(y_score)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def average_precision(y_true, y_score) -> float:
    y = _as_1d(y_true)
    s = _as_1d(y_score)
    if np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def harrell_cindex(time, event, risk) -> float:
    """Pairwise Harrell C-index. Larger `risk` = higher hazard."""
    time = _as_1d(time)
    event = np.asarray(event, dtype=int).reshape(-1)
    risk = _as_1d(risk)
    n = len(time)
    concordant = 0.0
    permissible = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if event[i] == 1 and time[i] < time[j]:
                permissible += 1
                if risk[i] > risk[j]:
                    concordant += 1
                elif risk[i] == risk[j]:
                    concordant += 0.5
            elif event[j] == 1 and time[j] < time[i]:
                permissible += 1
                if risk[j] > risk[i]:
                    concordant += 1
                elif risk[i] == risk[j]:
                    concordant += 0.5
    return concordant / permissible if permissible > 0 else float("nan")


def youden_threshold(y_true, y_score) -> float:
    y = _as_1d(y_true)
    s = _as_1d(y_score)
    if np.unique(y).size < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def confusion_at(y_true, y_score, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    pred = (_as_1d(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensitivity": float(tp / (tp + fn + 1e-9)),
        "specificity": float(tn / (tn + fp + 1e-9)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def expected_calibration_error(y_true, y_score, n_bins: int = 10) -> float:
    y = _as_1d(y_true)
    s = np.clip(_as_1d(y_score), 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (s >= lo) & (s < hi) if hi < 1 else (s >= lo) & (s <= hi)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(y[mask].mean() - s[mask].mean())
    return float(ece)


def calibration_table(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    y = _as_1d(y_true)
    s = np.clip(_as_1d(y_score), 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (s >= lo) & (s < hi) if hi < 1 else (s >= lo) & (s <= hi)
        if not np.any(mask):
            rows.append(dict(bin=i, lo=lo, hi=hi, n=0, mean_p=np.nan, frac_pos=np.nan))
            continue
        rows.append(
            dict(
                bin=i,
                lo=float(lo),
                hi=float(hi),
                n=int(mask.sum()),
                mean_p=float(s[mask].mean()),
                frac_pos=float(y[mask].mean()),
            )
        )
    return pd.DataFrame(rows)


def integrated_brier(
    time,
    event,
    surv_curves: np.ndarray,
    time_grid: np.ndarray,
    t_max: float | None = None,
) -> float:
    """IBS on a discrete survival grid. `surv_curves` is [N, T] S(t)."""
    time = _as_1d(time)
    event = np.asarray(event, dtype=int).reshape(-1)
    S = np.asarray(surv_curves, dtype=float)
    grid = np.asarray(time_grid, dtype=float)
    if t_max is None:
        t_max = float(np.nanpercentile(time, 80))
    keep = grid <= t_max
    if keep.sum() < 2:
        return float("nan")
    grid = grid[keep]
    S = S[:, keep]
    scores = []
    for t, col in zip(grid, S.T):
        # IPCW-free discrete Brier (Graf et al. style without KM weights)
        term = np.where(time > t, (col - 1.0) ** 2, 0.0)
        term = np.where((time <= t) & (event == 1), (col - 0.0) ** 2, term)
        scores.append(float(np.mean(term)))
    return float(np.mean(scores)) if scores else float("nan")


def bootstrap_metric(y_true, y_score, fn, n_boot: int = 2000, seed: int = 42) -> dict:
    y = _as_1d(y_true)
    s = _as_1d(y_score)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        try:
            val = fn(y[idx], s[idx])
        except Exception:
            val = float("nan")
        if np.isfinite(val):
            stats.append(float(val))
    if not stats:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    arr = np.asarray(stats)
    return {
        "mean": float(arr.mean()),
        "lo": float(np.quantile(arr, 0.025)),
        "hi": float(np.quantile(arr, 0.975)),
        "n": int(len(arr)),
    }


def eval_pred_frame(df: pd.DataFrame) -> dict:
    out: dict[str, float] = {"n": float(len(df))}
    if {"y_true", "y_score"}.issubset(df.columns):
        out["auc"] = binary_auc(df["y_true"], df["y_score"])
        out["ap"] = average_precision(df["y_true"], df["y_score"])
        out["brier"] = float(brier_score_loss(df["y_true"], df["y_score"]))
        out["ece"] = expected_calibration_error(df["y_true"], df["y_score"])
        thr = youden_threshold(df["y_true"], df["y_score"])
        out["youden"] = thr
        out.update({f"cm_{k}": v for k, v in confusion_at(df["y_true"], df["y_score"], thr).items() if k != "threshold"})
    if {"os_months", "os_event", "risk"}.issubset(df.columns):
        out["cindex"] = harrell_cindex(df["os_months"], df["os_event"], df["risk"])
    return out


def eval_pred_csv(path: str | Path) -> dict:
    return eval_pred_frame(pd.read_csv(path))
