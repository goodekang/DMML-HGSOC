"""Supplementary Figure S1 — decision curve analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import MODEL_COLORS, RES, save


def _net_benefit(y, s, thresholds):
    n = len(y)
    out = []
    for t in thresholds:
        pred = s >= t
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        out.append(tp / n - fp / n * (t / (1 - t + 1e-9)))
    return np.array(out)


def figS1_dca():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    thr = np.linspace(0.05, 0.85, 60)
    panels = [
        (
            axes[0],
            {
                "Clinical only": RES / "predictions" / "clinical_only_internal.csv",
                "Pathology-only": RES / "predictions" / "pathology_abmil_internal.csv",
                "DeepHRD": RES / "predictions" / "deephrd_internal.csv",
                "DMML (proposed)": RES / "predictions" / "dmml_internal_test.csv",
            },
            "A   DCA – internal (n=160)",
        ),
        (
            axes[1],
            {
                "Clinical only": RES / "predictions" / "clinical_only_cptac.csv",
                "Pathology-only": RES / "predictions" / "pathology_abmil_cptac.csv",
                "DeepHRD": RES / "predictions" / "deephrd_cptac.csv",
                "DMML (proposed)": RES / "predictions" / "dmml_cptac.csv",
            },
            "B   DCA – CPTAC-OV external (n=102)",
        ),
    ]
    for ax, models, title in panels:
        ref = pd.read_csv(list(models.values())[-1])
        prev = float(ref["y_true"].mean())
        ax.plot(thr, [prev - (1 - prev) * t / (1 - t + 1e-9) for t in thr], color="#888", lw=1.2, ls="-.", label="Treat all")
        ax.axhline(0, color="k", lw=0.8, label="Treat none")
        for name, path in models.items():
            df = pd.read_csv(path)
            nb = _net_benefit(df["y_true"].to_numpy(), df["y_score"].to_numpy(), thr)
            ax.plot(thr, nb, color=MODEL_COLORS[name], lw=2.4 if "DMML" in name else 1.3, label=name)
        ax.set_xlabel("Threshold probability")
        ax.set_ylabel("Net benefit")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.legend(fontsize=8.2, frameon=False)
        ax.set_xlim(0.05, 0.85)
        ax.set_ylim(-0.05, 0.35)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "figS1_dca")


if __name__ == "__main__":
    figS1_dca()
