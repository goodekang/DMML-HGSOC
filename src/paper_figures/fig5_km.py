"""Figure 5 — four-cohort Kaplan–Meier with number-at-risk tables."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from .style import BLUE, RED, RES, save


def _plot_km(ax, csv_path, title, ylabel):
    df = pd.read_csv(csv_path)
    time = df["time"].to_numpy()
    event = df["event"].to_numpy()
    high = df["high_risk"].to_numpy()
    for risk, color, lab, ls in [
        (0, BLUE, "Low-risk", "-"),
        (1, RED, "High-risk", "--"),
    ]:
        sub = high == risk
        kmf = KaplanMeierFitter()
        kmf.fit(time[sub], event_observed=event[sub], label=lab)
        kmf.plot_survival_function(ax=ax, color=color, ci_show=True, lw=2.0, linestyle=ls)
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.set_xlabel("Time (months)", labelpad=10)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.05)
    risk_times = [0, 24, 48, 72, 96]
    ax.set_xticks(risk_times)
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    risk_y_head, risk_y_low, risk_y_high = -0.25, -0.32, -0.39
    ax.text(-0.22, risk_y_head, "No. at risk", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="center", color="#333")
    ax.text(-0.22, risk_y_low, "Low-risk", transform=ax.transAxes, fontsize=7.8, ha="left", va="center", color="#333")
    ax.text(-0.22, risk_y_high, "High-risk", transform=ax.transAxes, fontsize=7.8, ha="left", va="center", color="#333")
    for t_ in risk_times:
        n_low = int((time[high == 0] >= t_).sum())
        n_high = int((time[high == 1] >= t_).sum())
        ax.text(t_, risk_y_low, f"{n_low}", transform=ax.get_xaxis_transform(), fontsize=7.8, ha="center", va="center", color="#333")
        ax.text(t_, risk_y_high, f"{n_high}", transform=ax.get_xaxis_transform(), fontsize=7.8, ha="center", va="center", color="#333")


def fig5_km():
    fig, axes = plt.subplots(2, 2, figsize=(10, 10.2), gridspec_kw=dict(hspace=0.82, wspace=0.28))
    _plot_km(axes[0, 0], RES / "curves" / "km_os_internal.csv", "A   Overall survival – internal test (n=160)", "OS probability")
    _plot_km(axes[0, 1], RES / "curves" / "km_pfs_internal.csv", "B   PFS – internal test (n=160)", "PFS probability")
    _plot_km(axes[1, 0], RES / "curves" / "km_os_cptac.csv", "C   Overall survival – CPTAC-OV external (n=102)", "OS probability")
    _plot_km(
        axes[1, 1],
        RES / "curves" / "km_os_transcriptomic.csv",
        "D   Overall survival – transcriptomic meta-cohort (n=378)",
        "OS probability",
    )
    save(fig, "fig5_km")


if __name__ == "__main__":
    fig5_km()
