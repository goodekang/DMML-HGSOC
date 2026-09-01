"""Evaluate prediction CSVs (AUC, AP, C-index, calibration, bootstrap)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.metrics import (
    bootstrap_metric,
    binary_auc,
    calibration_table,
    eval_pred_csv,
    eval_pred_frame,
    harrell_cindex,
    youden_threshold,
)

# Re-export for scripts that import from src.evaluate
__all__ = [
    "harrell_cindex",
    "eval_pred_csv",
    "eval_pred_frame",
    "binary_auc",
]


def format_metrics(metrics: dict) -> str:
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}: {v:.4f}")
        else:
            parts.append(f"{k}: {v}")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="prediction CSV with y_true/y_score (and optional OS columns)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap draws for AUC CI")
    ap.add_argument("--out-cal", default=None, help="optional calibration-bin CSV")
    args = ap.parse_args(argv)

    path = Path(args.pred)
    df = pd.read_csv(path)
    metrics = eval_pred_frame(df)
    print(f"file: {path.as_posix()}  n={len(df)}")
    print(format_metrics(metrics))
    if {"y_true", "y_score"}.issubset(df.columns) and args.bootstrap > 0:
        boot = bootstrap_metric(df["y_true"], df["y_score"], binary_auc, n_boot=args.bootstrap, seed=42)
        print(f"auc_bootstrap: {boot['mean']:.4f}  95%CI {boot['lo']:.4f}–{boot['hi']:.4f}  draws={boot['n']}")
        thr = youden_threshold(df["y_true"], df["y_score"])
        print(f"youden_threshold: {thr:.4f}")
    if args.out_cal and {"y_true", "y_score"}.issubset(df.columns):
        cal = calibration_table(df["y_true"], df["y_score"])
        Path(args.out_cal).parent.mkdir(parents=True, exist_ok=True)
        cal.to_csv(args.out_cal, index=False)
        print(f"wrote {args.out_cal}")


if __name__ == "__main__":
    main()
