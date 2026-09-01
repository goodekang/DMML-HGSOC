"""Figure 4 — internal/external ROC + calibration (prediction CSVs)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, roc_curve

from .style import MODEL_COLORS, RED, RES, save


def _roc_from_pred(csv_path):
    df = pd.read_csv(csv_path)
    fpr, tpr, _ = roc_curve(df["y_true"], df["y_score"])
    return fpr, tpr, auc(fpr, tpr)


def fig4_performance():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.8))
    ax_int, ax_ext, ax_cal = axes

    preds_int = {
        "Clinical only": RES / "predictions" / "clinical_only_internal.csv",
        "Pathology-only": RES / "predictions" / "pathology_abmil_internal.csv",
        "Radiomics-only": RES / "predictions" / "radiomics_only_internal.csv",
        "DeepHRD": RES / "predictions" / "deephrd_internal.csv",
        "DMML (proposed)": RES / "predictions" / "dmml_internal_test.csv",
    }
    for name, path in preds_int.items():
        fpr, tpr, a = _roc_from_pred(path)
        lw = 2.2 if "DMML" in name else 1.1
        suffix = ", n=42" if name == "Radiomics-only" else ""
        ax_int.plot(fpr, tpr, color=MODEL_COLORS[name], lw=lw, label=f"{name} ({a:.3f}{suffix})")
    ax_int.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_int.set_xlabel("1 – Specificity")
    ax_int.set_ylabel("Sensitivity")
    ax_int.set_title("A   ROC – internal test (n=160)", loc="left")
    ax_int.legend(fontsize=7.8, frameon=False, loc="lower right")
    ax_int.spines[["top", "right"]].set_visible(False)

    preds_ext = {
        "Clinical only": RES / "predictions" / "clinical_only_cptac.csv",
        "Pathology-only": RES / "predictions" / "pathology_abmil_cptac.csv",
        "DeepHRD": RES / "predictions" / "deephrd_cptac.csv",
        "DMML (proposed)": RES / "predictions" / "dmml_cptac.csv",
    }
    for name, path in preds_ext.items():
        fpr, tpr, a = _roc_from_pred(path)
        lw = 2.2 if "DMML" in name else 1.1
        ax_ext.plot(fpr, tpr, color=MODEL_COLORS[name], lw=lw, label=f"{name} ({a:.3f})")
    ax_ext.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_ext.set_xlabel("1 – Specificity")
    ax_ext.set_ylabel("Sensitivity")
    ax_ext.set_title("B   ROC – CPTAC-OV external (n=102)", loc="left")
    ax_ext.legend(fontsize=7.8, frameon=False, loc="lower right")
    ax_ext.spines[["top", "right"]].set_visible(False)

    for path, ls, mk, label in [
        (RES / "predictions" / "dmml_internal_test.csv", "-", "o", "DMML internal (n=160)"),
        (RES / "predictions" / "dmml_cptac.csv", "--", "s", "DMML external (n=102)"),
    ]:
        df = pd.read_csv(path)
        frac_pos, mean_pred = calibration_curve(df["y_true"], df["y_score"], n_bins=7, strategy="uniform")
        ax_cal.plot(mean_pred, frac_pos, ls + mk, color=RED, lw=1.8, ms=6, label=label)
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Fraction of positives")
    ax_cal.set_title("C   Calibration plot", loc="left")
    ax_cal.legend(fontsize=8.5, frameon=False)
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.15)
    ax_cal.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig4_performance")
    dmml_int = pd.read_csv(RES / "predictions" / "dmml_internal_test.csv")
    print(f"  fig4 DMML internal n={len(dmml_int)} mean_p={dmml_int['y_score'].mean():.3f}")


if __name__ == "__main__":
    fig4_performance()
