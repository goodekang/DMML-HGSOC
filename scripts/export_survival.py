"""Kaplan–Meier and Cox summaries from a prediction CSV.

Writes a sidecar next to the input; does not replace the frozen figure KM
tables under results/curves/km_*.csv.

Usage:
    python scripts/export_survival.py --pred results/predictions/dmml_internal_test.csv
    python scripts/export_survival.py --pred results/predictions/eval_forward_test.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import harrell_cindex
from src.utils import now_ts


def _log(msg: str) -> None:
    print(f"[{now_ts()}] INFO export.surv: {msg}", flush=True)


def km_table(time, event, label: str) -> pd.DataFrame:
    kmf = KaplanMeierFitter()
    kmf.fit(time, event_observed=event, label=label)
    sf = kmf.survival_function_.reset_index()
    sf.columns = ["time", "surv"]
    sf["arm"] = label
    return sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/predictions/dmml_internal_test.csv")
    ap.add_argument("--time-col", default="os_months")
    ap.add_argument("--event-col", default="os_event")
    ap.add_argument("--risk-col", default="risk")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = ROOT / args.pred
    df = pd.read_csv(path)
    for col in (args.time_col, args.event_col, args.risk_col):
        if col not in df.columns:
            raise SystemExit(f"{path} missing column {col}")
    time = df[args.time_col].to_numpy(float)
    event = df[args.event_col].to_numpy(int)
    risk = df[args.risk_col].to_numpy(float)
    high = risk >= np.median(risk)
    _log(f"n={len(df)}  events={int(event.sum())}  high={int(high.sum())}  low={int((~high).sum())}")

    cidx = harrell_cindex(time, event, risk)
    _log(f"Harrell C-index={cidx:.4f}")

    lr = logrank_test(time[high], time[~high], event[high], event[~high])
    _log(f"log-rank p={lr.p_value:.4g}")

    cox_df = pd.DataFrame({"time": time, "event": event, "high_risk": high.astype(int)})
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="time", event_col="event")
    hr = float(np.exp(cph.params_["high_risk"]))
    _log(f"Cox HR(high vs low)={hr:.3f}")

    tables = [
        km_table(time[high], event[high], "high"),
        km_table(time[~high], event[~high], "low"),
    ]
    out = Path(args.out) if args.out else path.with_name(path.stem + "_km_export.csv")
    if not out.is_absolute():
        out = ROOT / out
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    summary = path.with_name(path.stem + "_cox_export.csv") if args.out is None else out.with_name(out.stem + "_cox.csv")
    if args.out is None:
        summary = ROOT / "results" / "curves" / f"{path.stem}_cox_export.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [dict(n=len(df), events=int(event.sum()), cindex=cidx, logrank_p=float(lr.p_value), hr_high=hr)]
    ).to_csv(summary, index=False)
    _log(f"wrote {out.as_posix()}")
    _log(f"wrote {summary.as_posix()}")


if __name__ == "__main__":
    main()
