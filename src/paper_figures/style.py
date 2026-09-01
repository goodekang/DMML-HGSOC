"""Shared academic style for manuscript result figures (Fig 3–6, S1–S4).

Inputs always come from results/ (or data/aux/cases for Fig 6 tiles).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = ROOT / "figures"
AUX = ROOT / "data" / "aux" / "cases"
DPI = 300

BLUE = "#2C6FAC"
RED = "#C0392B"
GREEN = "#27AE60"
ORANGE = "#E67E22"
PURPLE = "#8E44AD"
GREY = "#7F8C8D"
LGREY = "#BDC3C7"
TEAL = "#16A085"

MODEL_COLORS = {
    "Clinical only": GREY,
    "Pathology-only": TEAL,
    "Radiomics-only": ORANGE,
    "Clin+Rad": GREEN,
    "Clin+Path": PURPLE,
    "DeepHRD": LGREY,
    "RPV (Lu et al.)": "#A04000",
    "DMML (proposed)": RED,
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "lines.linewidth": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    }
)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", dpi=DPI)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"  Saved {name}.pdf / .png")
